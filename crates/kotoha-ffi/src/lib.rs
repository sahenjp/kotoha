#![allow(clippy::missing_safety_doc)]

mod config;

#[cfg(not(feature = "neural"))]
// The guard is pure Rust and is also used for candidate presentation without llama.cpp.
#[path = "../../kotoha-neural/src/guard.rs"]
mod guard;
#[cfg(not(feature = "neural"))]
use guard::{sanitize_with_context, should_bypass_neural};

#[cfg(unix)]
use std::ffi::c_long;
use std::ffi::{CStr, CString, c_char, c_int};
#[cfg(feature = "neural")]
use std::fs::File;
#[cfg(feature = "neural")]
use std::io::Read;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
#[cfg(feature = "neural")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use kotoha_config::{CompositionStyle, KotohaConfig};
#[cfg(feature = "neural")]
use kotoha_context::domain_dynamic_entries;
use kotoha_context::manager::truncate_tail;
use kotoha_context::{
    AppDomain, ContextManager, ContextSnapshot, HistoryDb, SpecialDictOptions,
    SystemClipboardProvider, UserDict, spawn_background_refresh_if_stale,
};
use kotoha_core::live::short_live_kana_reading;
use kotoha_core::{
    CommitResult, ConvertOptions, DynamicEntry, EmbeddingPredictor, EnglishDetector, HistoryBoosts,
    Lattice, Lexicon, LiveSession, RomajiOptions, SessionMode, SessionView, align_surface_segments,
    hira_to_kata, kata_to_hira, romaji_to_hiragana_with_options, to_fullwidth, to_halfwidth,
};
use kotoha_dict::{CompiledDict, DictError};
#[cfg(feature = "neural")]
use kotoha_neural::guard::{sanitize_with_context, should_bypass_neural};
#[cfg(feature = "neural")]
use kotoha_neural::{
    AnyNeuralEngine, KotohaNativeEngine, LlamaEngine, LlamaEngineConfig, NeuralError, PromptFormat,
    PromptInput, SpeculativeConverter,
};

#[cfg(not(feature = "neural"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum PromptFormat {
    #[default]
    ZenzV3,
    KotohaZenz,
    KotohaV1,
}

#[cfg(not(feature = "neural"))]
#[derive(Debug)]
struct WorkerEngine;

#[cfg(feature = "neural")]
enum WorkerEngine {
    Kotoha(Mutex<WorkerNative>),
    Llama(Mutex<Box<LlamaEngine>>),
}

#[cfg(feature = "neural")]
struct WorkerNative(KotohaNativeEngine);

// SAFETY: The native handle owns its model, backend and scratch buffers. GGML
// computes synchronously and the error string is copied on the calling thread.
// The mutex serializes all access, including across frontend worker threads.
#[cfg(feature = "neural")]
unsafe impl Send for WorkerNative {}
use serde::{Deserialize, Serialize};

use config::{
    config_file_fingerprint, resolve_prompt_format, romaji_options_from_config,
    session_options_from_config,
};

/// Verifier rounds per explicit conversion.
#[cfg(feature = "neural")]
const NEURAL_MAX_ROUNDS: usize = 3;
const MAX_NATIVE_NEURAL_CHARS: usize = 128;
/// Committed text retained as fallback left context when the focused
/// application cannot report surrounding text.
const PREVIOUS_COMMITTED_CONTEXT_CHARS: usize = 48;
/// Live suggestion slots kept for the exact surface, the raw ASCII, and its
/// acronym spelling before any appended spelling may take one.
const RESERVED_LEADING_CANDIDATES: usize = 3;
/// Debounce before a short literal reading is promoted to its contextual
/// conversion. The value follows Mozkey's default and keeps particles stable.
const LIVE_CONVERSION_DELAY: Duration = Duration::from_millis(228);
/// Minimum spacing between opt-in clipboard reads; the addon calls
/// `set_context` on every key event and clipboard helpers must not run per keystroke.
const CLIPBOARD_INGEST_INTERVAL: Duration = Duration::from_secs(2);

static LOGGED_CONTEXT_FAILURE: AtomicBool = AtomicBool::new(false);

pub struct KotohaEngine {
    dict: Arc<CompiledDict>,
    history_path: Option<PathBuf>,
    neural: Option<Arc<WorkerEngine>>,
    prompt_format: PromptFormat,
    config: KotohaConfig,
    watch_config: bool,
}

pub struct KotohaSession {
    dict: Arc<CompiledDict>,
    #[cfg_attr(not(feature = "neural"), allow(dead_code))]
    neural: Option<Arc<WorkerEngine>>,
    context: Option<ContextManager>,
    persistent_history_path: Option<PathBuf>,
    live: LiveSession,
    embedding: EmbeddingPredictor,
    previous_committed_surface: Option<String>,
    previous_transition_surface: Option<String>,
    selected_context_prediction: Option<(String, String)>,
    app_program: String,
    surrounding_left: String,
    is_password: bool,
    script_override: Option<ScriptOverride>,
    segment_script_overrides: Vec<SegmentScriptOverride>,
    live_history: Vec<LiveInputOp>,
    neural_presentation: Option<NeuralPresentation>,
    initial_selection_surface: Option<String>,
    initial_selection_segments: Vec<(String, String)>,
    selection_manual_choice: bool,
    composition_style: CompositionStyle,
    config: KotohaConfig,
    config_path: Option<PathBuf>,
    config_fingerprint: Option<(SystemTime, u64)>,
    last_config_check: Instant,
    cached_neural: Option<(String, String)>,
    whole_candidates: Vec<String>,
    special_candidates: Vec<DynamicEntry>,
    selected_prediction_reading: Option<String>,
    last_clipboard_ingest: Option<Instant>,
    /// Prompt template inherited from the engine, so the synchronous verifier
    /// and the async worker never disagree.
    prompt_format: PromptFormat,
    /// Mirrors `engine.neural.is_some()`: whether the async split has anything
    /// to dispatch for this session.
    neural_available: bool,
    /// Context of the last lattice edit, shared with the request builder.
    last_snapshot: Option<Arc<ContextSnapshot>>,
    /// Request IDs survive replacements of the underlying live composition.
    next_request_id: u64,
    /// (Request ID, live revision at dispatch).
    pending_request: Option<(u64, u64)>,
    /// Last text-altering live input used by the debounced conversion pass.
    live_input_started: Option<(u64, Instant)>,
    live_conversion_delay: Duration,
}

/// The request a frontend hands to `kotoha_engine_infer_neural()`. It carries
/// everything the worker needs, so the worker never touches a `KotohaSession`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct NeuralRequest {
    revision: u64,
    reading: String,
    context: String,
    app_domain: String,
    rag: String,
    #[serde(default = "default_true")]
    enable_datetime_candidates: bool,
    #[serde(default = "default_neural_context_chars")]
    neural_max_context_chars: usize,
}

fn default_true() -> bool {
    true
}

fn default_neural_context_chars() -> usize {
    KotohaConfig::default().neural_max_context_chars
}

fn neural_app_domain(format: PromptFormat, domain: AppDomain) -> &'static str {
    match (format, domain) {
        (PromptFormat::KotohaV1 | PromptFormat::KotohaZenz, AppDomain::General) => "generic",
        (_, domain) => domain.as_tag(),
    }
}

impl NeuralRequest {
    fn format_rag(snapshot: &ContextSnapshot, format: PromptFormat) -> String {
        match format {
            PromptFormat::ZenzV3 => snapshot.format_rag_prefix(),
            PromptFormat::KotohaZenz | PromptFormat::KotohaV1 => snapshot
                .rag_hints
                .iter()
                .map(|hint| format!("{}={}", hint.reading, hint.surface))
                .chain(
                    snapshot
                        .clipboard_terms
                        .iter()
                        .map(|term| format!("clipboard:{term}")),
                )
                .collect::<Vec<_>>()
                .join("; "),
        }
    }
}

#[derive(Debug, Serialize)]
#[cfg(feature = "neural")]
struct NeuralResult<'a> {
    revision: u64,
    surface: &'a str,
}

/// The verifier's whole-composition preview, paired with the revision it was
/// produced for. kotoha-core keeps the preview beside the lattice segments
/// instead of inside them, so the presented view is rebuilt from it: the
/// preedit, the focused candidate list and the committed text then all show
/// the same surface.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NeuralPresentation {
    revision: u64,
    neural_surface: String,
    surface: String,
    selected: usize,
    live_suggestions: Option<Vec<(String, String)>>,
}

// The threading contract documented in include/kotoha.h: an engine may be
// shared across threads, a session may only move between them.
const _: () = {
    const fn require_send_sync<T: Send + Sync>() {}
    const fn require_send<T: Send>() {}
    require_send_sync::<KotohaEngine>();
    require_send::<KotohaSession>();
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptScope {
    Whole,
    Focused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScriptOverride {
    revision: u64,
    kind: u8,
    scope: ScriptScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SegmentScriptOverride {
    revision: u64,
    start: usize,
    end: usize,
    kind: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveInputOp {
    Ascii(char),
    Backspace,
    Delete,
    MoveCursor(isize),
    Home,
    End,
}

impl KotohaEngine {
    fn open(
        path: &Path,
        history_path: Option<PathBuf>,
        neural: Option<Arc<WorkerEngine>>,
    ) -> Result<Self, DictError> {
        Ok(Self {
            dict: Arc::new(CompiledDict::open(path)?),
            history_path,
            neural,
            prompt_format: PromptFormat::default(),
            config: KotohaConfig::default(),
            watch_config: false,
        })
    }

    /// Opens the engine the way the addon does: configuration file first, then
    /// explicit environment overrides.
    fn from_config(
        path: &Path,
        config: &KotohaConfig,
        neural: Option<Arc<WorkerEngine>>,
    ) -> Result<Self, DictError> {
        let mut engine = Self::open(path, config.history_path(env_lookup), neural)?;
        let model_path = config.resolve_model_path(env_lookup);
        engine.prompt_format = resolve_prompt_format(config.prompt_format, model_path.as_deref());
        engine.watch_config = true;
        engine.config = config.clone();
        refresh_model_catalog(config);
        Ok(engine)
    }
}

impl KotohaSession {
    fn new(engine: &KotohaEngine) -> Self {
        let config_path = engine
            .watch_config
            .then(kotoha_config::config_path)
            .flatten();
        let config_fingerprint = config_path.as_deref().and_then(config_file_fingerprint);
        let config = if engine.watch_config
            && let Some(path) = config_path.as_deref()
        {
            match KotohaConfig::try_load_from_path(path) {
                Ok(Some(config)) => config,
                Ok(None) => default_config_with_env(),
                Err(_) => engine.config.clone(),
            }
        } else {
            engine.config.clone()
        };
        let mut context = open_context(
            config
                .enable_history
                .then_some(engine.history_path.as_deref())
                .flatten(),
        );
        if let Some(context) = context.as_mut() {
            configure_context(context, &config, None);
        }
        Self {
            dict: Arc::clone(&engine.dict),
            neural: engine.neural.clone(),
            context,
            persistent_history_path: engine.history_path.clone(),
            live: LiveSession::with_options(session_options_from_config(&config)),
            embedding: EmbeddingPredictor::new(),
            previous_committed_surface: None,
            previous_transition_surface: None,
            selected_context_prediction: None,
            app_program: String::new(),
            surrounding_left: String::new(),
            is_password: false,
            script_override: None,
            segment_script_overrides: Vec::new(),
            live_history: Vec::new(),
            neural_presentation: None,
            initial_selection_surface: None,
            initial_selection_segments: Vec::new(),
            selection_manual_choice: false,
            composition_style: config.composition_style,
            config,
            config_path,
            config_fingerprint,
            last_config_check: Instant::now(),
            cached_neural: None,
            whole_candidates: Vec::new(),
            special_candidates: Vec::new(),
            selected_prediction_reading: None,
            last_clipboard_ingest: None,
            prompt_format: engine.prompt_format,
            neural_available: engine.neural.is_some(),
            last_snapshot: None,
            next_request_id: 1,
            pending_request: None,
            live_input_started: None,
            live_conversion_delay: LIVE_CONVERSION_DELAY,
        }
    }

    fn apply_runtime_config(&mut self, config: KotohaConfig) {
        let history_transition = self.config.enable_history != config.enable_history;
        self.live.set_options(session_options_from_config(&config));
        self.composition_style = config.composition_style;
        if let Some(context) = self.context.as_mut() {
            if history_transition {
                let replacement = if config.enable_history {
                    self.persistent_history_path
                        .as_deref()
                        .and_then(|path| {
                            if let Some(parent) = path
                                .parent()
                                .filter(|parent| !parent.as_os_str().is_empty())
                            {
                                std::fs::create_dir_all(parent).ok()?;
                            }
                            HistoryDb::open(path).ok()
                        })
                        .or_else(|| HistoryDb::open_in_memory().ok())
                } else {
                    HistoryDb::open_in_memory().ok()
                };
                if let Some(replacement) = replacement {
                    *context.history_mut() = replacement;
                }
            }
            configure_context(context, &config, Some(&self.config));
        }
        if history_transition {
            self.clear_commit_context();
        }
        if history_transition || !config.enable_auto_learning {
            self.previous_transition_surface = None;
        }
        if history_transition && !config.enable_history {
            self.embedding = EmbeddingPredictor::new();
        }
        if !self.config.auto_fetch_ai_models {
            refresh_model_catalog(&config);
        }
        self.special_candidates.clear();
        self.config = config;
    }

    fn reload_config(&mut self) -> bool {
        let Some(path) = self.config_path.clone() else {
            return false;
        };
        let fingerprint = config_file_fingerprint(&path);
        if fingerprint == self.config_fingerprint {
            return false;
        }
        self.config_fingerprint = fingerprint;
        match KotohaConfig::try_load_from_path(&path) {
            Ok(Some(config)) => {
                self.apply_runtime_config(config);
                true
            }
            Ok(None) => {
                self.apply_runtime_config(default_config_with_env());
                true
            }
            Err(_) => false,
        }
    }

    /// Throttled config-file watcher. The 500 ms ceiling keeps one stat call
    /// far below per-keystroke noise while making UX edits feel immediate.
    fn maybe_reload_config(&mut self) {
        if self.last_config_check.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.last_config_check = Instant::now();
        self.reload_config();
    }

    fn clear_commit_context(&mut self) {
        self.previous_committed_surface = None;
        self.previous_transition_surface = None;
        if let Some(context) = self.context.as_mut() {
            context.clear_context();
        }
    }

    fn reset_live(&mut self) {
        self.live = LiveSession::with_options(self.live.options());
        self.clear_composition_state();
    }

    // Request IDs must remain monotonic across compositions.
    fn clear_composition_state(&mut self) {
        self.last_snapshot = None;
        self.script_override = None;
        self.segment_script_overrides.clear();
        self.live_history.clear();
        self.neural_presentation = None;
        self.initial_selection_surface = None;
        self.initial_selection_segments.clear();
        self.selection_manual_choice = false;
        self.cached_neural = None;
        self.whole_candidates.clear();
        self.special_candidates.clear();
        self.selected_prediction_reading = None;
        self.pending_request = None;
        self.selected_context_prediction = None;
        self.live_input_started = None;
    }

    /// Escape from selection returns to the live preedit instead of discarding
    /// what the user typed. Replays recorded edit ops when available so
    /// mid-composition cursor and pending boundaries survive selection.
    fn revert_selection(&mut self, restore_reading: bool) {
        let options = self.live.options();
        let raw = self.live.view().raw_ascii;
        let has_history = !self.live_history.is_empty();
        if !has_history && raw.is_empty() {
            self.reset_live();
            return;
        }
        let snapshot = self.last_snapshot.clone().unwrap_or_default();
        let lexicon = ContextLexicon::new_with_datetime(
            self.dict.as_ref(),
            &snapshot,
            self.config.enable_datetime_candidates,
        );
        let mut live = LiveSession::with_options(options);
        if has_history {
            for op in &self.live_history {
                match *op {
                    LiveInputOp::Ascii(character) => {
                        live.push_ascii(character, &lexicon);
                    }
                    LiveInputOp::Backspace => {
                        live.backspace(&lexicon);
                    }
                    LiveInputOp::Delete => {
                        live.delete_forward(&lexicon);
                    }
                    LiveInputOp::MoveCursor(delta) => {
                        live.move_cursor(delta, &lexicon);
                    }
                    LiveInputOp::Home => {
                        live.cursor_home(&lexicon);
                    }
                    LiveInputOp::End => {
                        live.cursor_end(&lexicon);
                    }
                }
            }
        } else {
            for character in raw.chars() {
                if character.is_ascii() {
                    live.push_ascii(character, &lexicon);
                } else {
                    let mut buffer = [0_u8; 4];
                    live.push_kana(character.encode_utf8(&mut buffer), &lexicon);
                }
            }
        }
        self.live = live;
        self.clear_script_overrides();
        self.neural_presentation = None;
        self.initial_selection_surface = None;
        self.initial_selection_segments.clear();
        self.selection_manual_choice = false;
        self.selected_prediction_reading = None;
        self.selected_context_prediction = None;
        self.pending_request = None;
        self.whole_candidates = self.compute_whole_candidates(&self.live.view().reading);
        if restore_reading {
            let view = self.live.view();
            if !view.reading.is_empty() {
                self.script_override = Some(ScriptOverride {
                    revision: view.revision,
                    kind: 0,
                    scope: ScriptScope::Whole,
                });
            }
        }
    }

    fn has_script_override(&self, revision: u64) -> bool {
        self.script_override
            .is_some_and(|script| script.revision == revision)
            || self
                .segment_script_overrides
                .iter()
                .any(|entry| entry.revision == revision)
    }

    fn clear_script_overrides(&mut self) {
        self.script_override = None;
        self.segment_script_overrides.clear();
    }

    fn clear_focused_script_override(&mut self, view: &SessionView) {
        self.script_override = None;
        if let Some(segment) = view.segments.get(view.focused_segment) {
            self.segment_script_overrides.retain(|entry| {
                entry.revision == view.revision
                    && !(entry.start == segment.start && entry.end == segment.end)
            });
        }
    }

    fn record_live_op(&mut self, prev_mode: SessionMode, op: LiveInputOp) {
        if prev_mode == SessionMode::Selecting {
            self.live_history.clear();
            return;
        }
        if self.live.view().mode == SessionMode::Direct {
            self.live_history.clear();
        } else {
            self.live_history.push(op);
        }
    }

    fn refresh_snapshot_for_context(&mut self) {
        let reading = self.live.view().reading;
        let lattice_special: Vec<DynamicEntry> = self
            .special_candidates
            .iter()
            .filter(|entry| !is_based_number_key(&entry.reading))
            .cloned()
            .collect();
        let mut snapshot = self.snapshot_for(&reading, &lattice_special);
        if !self.dict.exact_lookup(&reading).is_empty() {
            Self::remove_strict_substring_history(&mut snapshot, &reading);
        }
        self.last_snapshot = Some(Arc::new(snapshot));
    }

    fn note_live_input(&mut self) {
        let view = self.live.view();
        self.live_input_started =
            (view.mode == SessionMode::LiveComposing).then_some((view.revision, Instant::now()));
    }

    /// Promote a short literal reading to the lattice's contextual conversion
    /// only after input has been quiet for the debounce interval. The lattice
    /// result is a presentation of this exact reading, not a prediction, and
    /// it never includes text from the invisible context.
    fn maybe_apply_delayed_live_conversion(&mut self) {
        let Some((edited_revision, started)) = self.live_input_started else {
            return;
        };
        if started.elapsed() < self.live_conversion_delay {
            return;
        }
        let view = self.live.view();
        if view.revision != edited_revision
            || view.mode != SessionMode::LiveComposing
            || self.composition_style != CompositionStyle::Live
            || self.is_passthrough_focus()
            || !view.pending_romaji.is_empty()
            || self.has_script_override(view.revision)
            || self.active_presentation(view.revision).is_some()
        {
            return;
        }
        let kana_chars = view.reading.chars().count();
        if !(2..=3).contains(&kana_chars) || !is_hiragana_reading(&view.reading) {
            return;
        }
        let visible = active_display_text(&view);
        let Some(surface) = self
            .cached_neural_surface(&view.reading)
            .or_else(|| self.whole_candidates.first().cloned())
        else {
            return;
        };
        if surface == visible || surface == view.reading {
            return;
        }
        self.neural_presentation = Some(NeuralPresentation {
            revision: view.revision,
            neural_surface: surface.clone(),
            surface,
            selected: 0,
            live_suggestions: None,
        });
    }

    fn drop_pending_romaji(&mut self) {
        let pending_chars = self.live.view().pending_romaji.chars().count();
        if pending_chars == 0 {
            return;
        }
        let reading = self.live.view().reading;
        self.apply_edit(&reading, |live, lexicon| {
            for _ in 0..pending_chars {
                live.backspace(lexicon);
            }
        });
    }

    fn clear_selection_tracking(&mut self) {
        self.initial_selection_surface = None;
        self.initial_selection_segments.clear();
        self.selection_manual_choice = false;
    }

    fn capture_selection_baseline(&mut self) {
        let view = self.decorated_view();
        if view.mode != SessionMode::Selecting {
            return;
        }
        self.initial_selection_surface = Some(active_display_text(&view));
        self.initial_selection_segments = view
            .segments
            .iter()
            .map(|segment| (segment.reading.clone(), segment.surface.clone()))
            .collect();
        self.selection_manual_choice = false;
    }

    fn refresh_selection_baseline_for_neural(&mut self) {
        if self.live.view().mode == SessionMode::Selecting && !self.selection_manual_choice {
            self.capture_selection_baseline();
        }
    }

    /// True when the focus itself must bypass the IME entirely: an explicit
    /// password field or a password manager window.
    fn is_passthrough_focus(&self) -> bool {
        self.is_password || kotoha_context::PrivacyGuard::is_password_manager(&self.app_program)
    }

    /// True when privacy suppression is required. Sensitive surrounding text
    /// blocks history, clipboard ingestion and context hints, but unlike a
    /// password focus it must not disable Japanese composition.
    fn is_sensitive(&self) -> bool {
        self.is_passthrough_focus()
            || self
                .context
                .as_ref()
                .is_some_and(ContextManager::is_sensitive)
    }

    fn effective_left_context<'a>(&'a self, snapshot: &'a ContextSnapshot) -> &'a str {
        if !self.surrounding_left.is_empty() {
            return snapshot.left_context.as_str();
        }
        self.previous_committed_surface
            .as_deref()
            .filter(|previous| !previous.is_empty())
            .unwrap_or(snapshot.left_context.as_str())
    }

    fn append_previous_committed_surface(&mut self, surface: &str) {
        let mut committed = self.previous_committed_surface.take().unwrap_or_default();
        committed.push_str(surface);
        let committed = truncate_tail(&committed, PREVIOUS_COMMITTED_CONTEXT_CHARS);
        self.previous_committed_surface = (!committed.is_empty()).then_some(committed);
    }

    /// Reading the composition will hold once `extra` romaji arrives, so the
    /// snapshot describes the text the lattice is about to convert.
    fn predicted_reading(&self, extra: &str) -> String {
        let view = self.live.view();
        let mut reading = view.reading;
        if !view.pending_romaji.is_empty() || !extra.is_empty() {
            let mut romaji = view.pending_romaji;
            romaji.push_str(extra);
            reading.push_str(&romaji_to_hiragana_with_options(
                &romaji,
                romaji_options_from_config(&self.config),
            ));
        }
        reading
    }

    fn special_for(&self, key: &str) -> Vec<DynamicEntry> {
        if self.is_sensitive() || DATE_TIME_READINGS.contains(&key) {
            return Vec::new();
        }
        // Space and cursor edits may rebuild the lattice for the same input.
        // Keep generated values identical to the ones already in the popup.
        if self
            .special_candidates
            .first()
            .is_some_and(|entry| entry.reading == key)
        {
            return self.special_candidates.clone();
        }
        self.context
            .as_ref()
            .map_or_else(Vec::new, |context| context.special_candidates(key))
    }

    fn snapshot_for(&mut self, reading: &str, special: &[DynamicEntry]) -> ContextSnapshot {
        if self.is_password {
            return ContextSnapshot {
                is_sensitive: true,
                ..ContextSnapshot::default()
            };
        }
        let Some(context) = self.context.as_mut() else {
            return ContextSnapshot::default();
        };
        let mut snapshot = context
            .build_snapshot_with_special(reading, special.iter().cloned())
            .unwrap_or_else(|error| {
                warn_once(|| format!("context lookup failed ({error}); continuing without hints"));
                ContextSnapshot::default()
            });
        // Older versions could learn a literal candidate with its unfinished
        // keys attached. Ignore only those history pairs, preserving user entries.
        snapshot.history_boosts.retain(|(reading, surface), _| {
            if !has_pending_fragment(reading, surface) {
                return true;
            }
            snapshot
                .dynamic_entries
                .retain(|entry| entry.reading != *reading || entry.surface != *surface);
            snapshot
                .rag_hints
                .retain(|hint| hint.reading != *reading || hint.surface != *surface);
            false
        });
        snapshot
    }

    /// Removes learned entries that are only strict substrings of a reading
    /// the compiled dictionary can already convert as one word.
    fn remove_strict_substring_history(snapshot: &mut ContextSnapshot, reading: &str) {
        let substring_keys: Vec<(String, String)> = snapshot
            .history_boosts
            .keys()
            .filter(|(key_reading, _)| {
                !key_reading.is_empty()
                    && key_reading != reading
                    && reading.contains(key_reading.as_str())
            })
            .cloned()
            .collect();
        if substring_keys.is_empty() {
            return;
        }
        snapshot.dynamic_entries.retain(|entry| {
            !substring_keys
                .iter()
                .any(|(reading, surface)| entry.reading == *reading && entry.surface == *surface)
        });
        snapshot.rag_hints.retain(|hint| {
            !substring_keys
                .iter()
                .any(|(reading, surface)| hint.reading == *reading && hint.surface == *surface)
        });
        snapshot
            .history_boosts
            .retain(|key, _| !substring_keys.contains(key));
    }

    /// Applies an edit through the dictionary merged with the context
    /// snapshot, and returns the snapshot so callers can reuse it. The snapshot
    /// is shared, not cloned, so the async request builder reads it for free.
    fn apply_edit(
        &mut self,
        reading: &str,
        operation: impl FnOnce(&mut LiveSession, &dyn Lexicon),
    ) -> Arc<ContextSnapshot> {
        self.pending_request = None;
        self.selected_prediction_reading = None;
        self.selected_context_prediction = None;
        let mut special = self.special_for(reading);
        let lattice_special: Vec<DynamicEntry> = special
            .iter()
            .filter(|entry| !is_based_number_key(&entry.reading))
            .cloned()
            .collect();
        let mut snapshot = self.snapshot_for(reading, &lattice_special);
        if !self.dict.exact_lookup(reading).is_empty() {
            Self::remove_strict_substring_history(&mut snapshot, reading);
        }
        let snapshot = Arc::new(snapshot);
        let dict = Arc::clone(&self.dict);
        let lexicon = ContextLexicon::new_with_datetime(
            dict.as_ref(),
            &snapshot,
            self.config.enable_datetime_candidates,
        );
        operation(&mut self.live, &lexicon);
        let view = self.live.view();
        if view.mode == SessionMode::Direct {
            self.clear_composition_state();
            return snapshot;
        }
        self.neural_presentation = None;
        if self
            .cached_neural
            .as_ref()
            .is_some_and(|(reading, _)| *reading != view.reading)
        {
            self.cached_neural = None;
        }
        // The predicted reading can differ after a deletion or a pending key.
        // Match complete ASCII commands against the actual input (uuid → うういd).
        if reading != view.reading && reading != view.raw_ascii {
            special = self.special_for(&view.reading);
        }
        if special.is_empty()
            && view.raw_ascii != view.reading
            && view.raw_ascii.is_ascii()
            && (self.config.enable_convenience_conversions || self.config.enable_otaku_correction)
        {
            special = self.special_for(&view.raw_ascii);
        }
        special.extend(
            lexicon
                .date_entries
                .into_iter()
                .filter(|entry| entry.reading == view.reading),
        );
        self.special_candidates = special;
        self.last_snapshot = Some(Arc::clone(&snapshot));
        self.whole_candidates = self.compute_whole_candidates(&view.reading);
        snapshot
    }

    fn compute_whole_candidates(&self, reading: &str) -> Vec<String> {
        if reading.is_empty() {
            return Vec::new();
        }
        let default_snapshot;
        let snapshot = match self.last_snapshot.as_deref() {
            Some(snapshot) => snapshot,
            None => {
                default_snapshot = ContextSnapshot::default();
                &default_snapshot
            }
        };
        let lexicon = ContextLexicon::new_with_datetime(
            self.dict.as_ref(),
            snapshot,
            self.config.enable_datetime_candidates,
        );
        let mut candidates = Vec::new();
        for path in Lattice::new().convert_nbest(&lexicon, reading, 8, ConvertOptions::default()) {
            push_unique(&mut candidates, path.surface);
        }
        push_unique(&mut candidates, kata_to_hira(reading));
        push_unique(&mut candidates, hira_to_kata(reading));
        if let Some(kana) = romaji_kana_form(reading, romaji_options_from_config(&self.config)) {
            push_kana_candidates(&lexicon, &mut candidates, &kana);
        }
        candidates.retain(|candidate| !is_bogus_based_number_kana(reading, candidate));
        candidates
    }

    fn cached_neural_surface(&self, reading: &str) -> Option<String> {
        self.cached_neural
            .as_ref()
            .filter(|(cached_reading, _)| cached_reading == reading)
            .map(|(_, surface)| surface.clone())
    }

    /// Runs neural conversion on an explicit conversion when a model is
    /// loaded and the focus is not sensitive. This is the synchronous path used
    /// by [`kotoha_session_convert`]; the Fcitx5 addon uses the async split
    /// instead so a keystroke never waits for inference.
    #[cfg(feature = "neural")]
    fn apply_neural(&mut self, snapshot: &ContextSnapshot) {
        let Some(neural) = self.neural.clone() else {
            return;
        };
        if self.is_passthrough_focus() {
            return;
        }
        let view = self.live.view();
        if view.mode != SessionMode::Selecting || !valid_neural_reading(&view.reading) {
            return;
        }
        let left_context = self.effective_left_context(snapshot);
        if should_bypass_neural(&view.reading, left_context, self.lattice_draft(&view)) {
            return;
        }
        let dict = Arc::clone(&self.dict);
        let lexicon = ContextLexicon::new_with_datetime(
            dict.as_ref(),
            snapshot,
            self.config.enable_datetime_candidates,
        );
        let rag = if self.prompt_format == PromptFormat::KotohaZenz {
            NeuralRequest::format_rag(snapshot, self.prompt_format)
        } else {
            String::new()
        };
        let app_domain = if self.prompt_format == PromptFormat::KotohaV1
            && matches!(neural.as_ref(), WorkerEngine::Llama(_))
        {
            // Preserve the synchronous KotohaV1 prompt's default domain.
            ""
        } else {
            neural_app_domain(self.prompt_format, snapshot.app_domain)
        };
        let input = PromptInput::new(&view.reading, left_context).with_metadata(app_domain, &rag);
        match infer_surface(
            &neural,
            &lexicon,
            input,
            self.prompt_format,
            self.config.neural_max_context_chars,
        ) {
            Ok(surface) if surface.is_empty() => {}
            Ok(surface) => {
                if !self.adopt_neural_surface(view.revision, surface) {
                    warn_once(|| "neural draft was stale; keeping the lattice result".to_owned());
                }
            }
            Err(error) => {
                warn_once(|| {
                    format!("neural conversion failed ({error}); keeping the lattice result")
                });
            }
        }
    }

    #[cfg(not(feature = "neural"))]
    fn apply_neural(&mut self, _snapshot: &ContextSnapshot) {}

    fn lattice_draft<'a>(&'a self, view: &'a SessionView) -> &'a str {
        self.whole_candidates
            .first()
            .map_or(&view.display_text, String::as_str)
    }

    /// Whether the lattice already spells an uncontextualized short kana
    /// reading as one dictionary word, so a neural surface must not replace it.
    ///
    /// Without left context the model has nothing to disambiguate with, and its
    /// surface can only lose the word: はし → は市 segments 橋 out of the popup,
    /// きょう → 鏡 replaces 今日 while the dictionary ranks 鏡 far below it. The
    /// dictionary's own alternatives stay selectable; explicit context, history
    /// boosts and user choices still reach the model, and a surface that extends
    /// the word (今日 → 今日は) keeps it.
    fn keeps_exact_dictionary_word(&self, reading: &str, surface: &str, context: &str) -> bool {
        if !context.trim().is_empty()
            || !is_hiragana_reading(reading)
            || reading.chars().count() > MAX_EXACT_KANA_WORD_CHARS
        {
            return false;
        }
        let Some(top) = self.whole_candidates.first() else {
            return false;
        };
        surface != top
            && !surface.starts_with(top.as_str())
            && top != &kata_to_hira(reading)
            && top != &hira_to_kata(reading)
            && self
                .dict
                .exact_lookup(reading)
                .iter()
                .any(|entry| entry.surface == top)
    }

    /// Adopts a neural surface. Exact-reading surfaces that can be aligned are
    /// installed as native bunsetsu segments; unalignable surfaces keep the
    /// whole-sentence neural presentation fallback.
    fn adopt_presented_surface(&mut self, revision: u64, surface: String, cache: bool) -> bool {
        let view = self.live.view();
        let lattice_surface = view
            .segments
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect::<String>();
        let fallback_context = if self.surrounding_left.is_empty() {
            self.previous_committed_surface.as_deref().unwrap_or("")
        } else {
            self.surrounding_left.as_str()
        };
        let context = self
            .last_snapshot
            .as_ref()
            .map(|snapshot| self.effective_left_context(snapshot))
            .filter(|left| !left.is_empty())
            .unwrap_or(fallback_context);
        let Some(surface) =
            sanitize_with_context(&view.reading, &lattice_surface, &surface, context)
        else {
            return false;
        };
        if view.mode == SessionMode::Selecting
            && self.keeps_exact_dictionary_word(&view.reading, &surface, context)
        {
            return false;
        }
        let aligned =
            if view.mode == SessionMode::Selecting && self.selected_prediction_reading.is_none() {
                let default_snapshot;
                let snapshot = match self.last_snapshot.as_deref() {
                    Some(snapshot) => snapshot,
                    None => {
                        default_snapshot = ContextSnapshot::default();
                        &default_snapshot
                    }
                };
                let lexicon = ContextLexicon::new_with_datetime(
                    self.dict.as_ref(),
                    snapshot,
                    self.config.enable_datetime_candidates,
                );
                align_surface_segments(
                    &lexicon,
                    &view.reading,
                    &surface,
                    ConvertOptions::default(),
                    |_| None,
                )
            } else {
                None
            };

        if let Some(aligned) = aligned {
            if !self.live.apply_aligned_neural_segments(revision, aligned) {
                return false;
            }
            if cache {
                self.cached_neural = Some((view.reading.clone(), surface.clone()));
            }
            self.neural_presentation = None;
            self.whole_candidates.clear();
            if self.initial_selection_surface.is_none() {
                self.initial_selection_surface = Some(surface);
            }
            return true;
        }

        if !self.live.apply_neural_result(revision, surface.clone()) {
            return false;
        }
        if cache {
            self.cached_neural = Some((view.reading.clone(), surface.clone()));
        }
        if surface == lattice_surface {
            self.neural_presentation = None;
        } else {
            self.neural_presentation = Some(NeuralPresentation {
                revision,
                neural_surface: surface.clone(),
                surface,
                selected: 0,
                live_suggestions: None,
            });
        }
        true
    }

    fn adopt_neural_surface(&mut self, revision: u64, surface: String) -> bool {
        self.adopt_presented_surface(revision, surface, true)
    }

    fn presentation_candidates(&self, presentation: &NeuralPresentation) -> Vec<String> {
        let view = self.live.view();
        let cap = self.selection_candidate_cap();
        whole_presentation_candidates(presentation, &self.whole_candidates, &view.reading, cap)
    }

    /// Adopts one visible whole-composition candidate. The lattice top surface
    /// drops the preview so normal per-segment editing resumes; every other
    /// lattice whole-sentence candidate remains a whole-composition override.
    fn adopt_whole_candidate(&mut self, index: usize) -> bool {
        let view = self.live.view();
        let Some(presentation) = self.active_presentation(view.revision).cloned() else {
            return false;
        };
        let candidates = self.presentation_candidates(&presentation);
        let Some(chosen) = candidates.get(index).cloned() else {
            return false;
        };
        let prediction_reading = presentation
            .live_suggestions
            .as_ref()
            .and_then(|suggestions| suggestions.get(index))
            .and_then(|(_, full_reading)| {
                (full_reading != &view.reading).then(|| full_reading.clone())
            });
        let lattice_surface = view
            .segments
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect::<String>();
        if presentation.live_suggestions.is_none()
            && index > 0
            && chosen == lattice_surface
            && self
                .whole_candidates
                .first()
                .is_some_and(|candidate| candidate == &chosen)
        {
            self.drop_neural_preview();
            return true;
        }
        if !self.live.apply_neural_result(view.revision, chosen.clone()) {
            return false;
        }
        self.selected_prediction_reading = prediction_reading;
        if let Some(presentation) = self.neural_presentation.as_mut() {
            presentation.surface = chosen;
            presentation.selected = index;
        }
        true
    }

    /// Adopts a live completion without applying the neural hallucination
    /// length guard: history, curated phrases and trie entries are already
    /// deterministic completions of the typed reading.
    fn adopt_live_suggestion(
        &mut self,
        revision: u64,
        index: usize,
        suggestions: Vec<(String, String)>,
    ) -> bool {
        let Some((chosen, full_reading)) = suggestions.get(index).cloned() else {
            return false;
        };
        let typed_reading = self.live.view().reading;
        if !self.live.apply_neural_result(revision, chosen.clone()) {
            return false;
        }
        self.selected_prediction_reading = (full_reading != typed_reading).then_some(full_reading);
        self.neural_presentation = Some(NeuralPresentation {
            revision,
            neural_surface: chosen.clone(),
            surface: chosen,
            selected: index,
            live_suggestions: Some(suggestions),
        });
        true
    }

    /// Drops a neural preview on both layers. `next_candidate` is the only core
    /// operation that clears the override, so a forward/back pair restores the
    /// selected candidate while the presented lattice becomes authoritative.
    fn drop_neural_preview(&mut self) {
        self.selected_prediction_reading = None;
        self.selected_context_prediction = None;
        if self.neural_presentation.take().is_none() {
            return;
        }
        self.live.next_candidate();
        self.live.prev_candidate();
    }

    fn context_predictions(&self, reading: &str, display: &str) -> Vec<(String, String)> {
        if !self.config.enable_embedding_prediction || self.is_sensitive() || reading.is_empty() {
            return Vec::new();
        }

        const LIMIT: usize = 4;
        let left = self
            .surrounding_left
            .rsplit(['\n', '\r'])
            .next()
            .unwrap_or_default()
            .trim_end();
        let left = if left.is_empty() {
            self.previous_committed_surface
                .as_deref()
                .unwrap_or_default()
        } else {
            left
        };
        let mut predictions = Vec::new();
        if let Some(context) = self
            .context
            .as_ref()
            .filter(|context| context.history_enabled())
        {
            let mut history = context.predict_next_words(reading, LIMIT);
            if history.is_empty() {
                history = context
                    .history()
                    .predict_next_words(left, reading, context.app_domain(), LIMIT)
                    .unwrap_or_default();
            }
            predictions.extend(history.into_iter().map(|item| (item.surface, item.reading)));
        }
        predictions.extend(
            self.embedding
                .predict(left, reading, display, LIMIT)
                .into_iter()
                .map(|item| (item.surface, item.reading)),
        );
        // The popup replaces the composition. A next word unrelated to the
        // typed reading would silently discard the user's input on selection.
        predictions.retain(|(surface, full_reading)| {
            !surface.is_empty()
                && surface != display
                && full_reading.starts_with(reading)
                && !has_pending_fragment(full_reading, surface)
        });
        predictions
    }

    /// Builds the live popup as `(surface, complete reading)` pairs.
    /// Candidate 0 mirrors the visible live surface. The rest includes dictionary
    /// alternatives, prefix completions, and context predictions.
    fn build_live_suggestions(
        &self,
        view: &SessionView,
        trusted: &mut Vec<String>,
    ) -> Vec<(String, String)> {
        if view.mode != SessionMode::LiveComposing || view.reading.is_empty() {
            return Vec::new();
        }
        let reading = view.reading.clone();
        let short_literal = short_live_kana_reading(&view.reading);
        // A whole-reading core segment carries typo corrections in addition to
        // the lattice alternatives. Multi-segment candidates are scoped to the
        // focused bunsetsu and must not be presented as whole-composition text.
        let conversion_candidates = if view.segments.len() == 1
            && view.segments[0].start == 0
            && view.segments[0].end == view.reading.len()
            && !view.candidates.is_empty()
        {
            view.candidates.as_slice()
        } else {
            self.whole_candidates.as_slice()
        };
        let exact = if let Some(presentation) = self.active_presentation(view.revision) {
            presentation.surface.clone()
        } else if self.selected_prediction_reading.is_some() || short_literal {
            active_display_text(view)
        } else {
            self.cached_neural_surface(&reading)
                .or_else(|| conversion_candidates.first().cloned())
                .unwrap_or_else(|| reading.clone())
        };
        let mut suggestions = vec![(exact, reading.clone())];
        // Keep the two best conversions ahead of longer prefix completions.
        // A neural preview may already occupy the first slot.
        let leading = if short_literal {
            self.config.max_candidates
        } else {
            2
        };
        for surface in conversion_candidates.iter().take(leading) {
            if suggestions.iter().any(|(existing, _)| existing == surface) {
                continue;
            }
            suggestions.push((surface.clone(), reading.clone()));
            if suggestions.len() >= self.config.max_candidates {
                break;
            }
        }

        if self.config.enable_predictions && reading.chars().count() >= 2 {
            let mut predictive = Vec::new();
            if let Some(context) = self.context.as_ref() {
                for prediction in context.predict_prefix(&reading, 4) {
                    if has_pending_fragment(&prediction.reading, &prediction.surface) {
                        continue;
                    }
                    trusted.push(prediction.surface.clone());
                    predictive.push((prediction.surface, prediction.reading));
                }
            }
            for prediction in self.dict.predict_prefix(&reading, 4, 384) {
                if prediction.cost <= 8_500 {
                    predictive.push((prediction.surface, prediction.reading));
                }
            }
            for (surface, full_reading) in predictive {
                if full_reading == reading
                    || suggestions.iter().any(|(existing, _)| existing == &surface)
                {
                    continue;
                }
                suggestions.push((surface, full_reading));
                if suggestions.len() >= self.config.max_candidates.min(5) {
                    break;
                }
            }
        }
        for surface in conversion_candidates {
            if suggestions.iter().any(|(existing, _)| existing == surface) {
                continue;
            }
            suggestions.push((surface.clone(), reading.clone()));
            if suggestions.len() >= self.config.max_candidates {
                break;
            }
        }
        suggestions.truncate(self.config.max_candidates);
        if suggestions.len() < self.config.max_candidates && !self.has_script_override(view.revision)
        {
            let display_without_pending = active_display_text(view);
            for prediction in self.context_predictions(&reading, &display_without_pending) {
                if suggestions
                    .iter()
                    .all(|(surface, _)| surface != &prediction.0)
                {
                    suggestions.push(prediction);
                    if suggestions.len() == self.config.max_candidates {
                        break;
                    }
                }
            }
        }
        // Keep the exact live surface first and exclude unfinished keys. Known
        // words get a slot before predictions, even when the popup is full.
        if let Some(raw) = view.raw_ascii.strip_suffix(&view.pending_romaji)
            && raw.bytes().all(|byte| byte.is_ascii_lowercase())
            && (raw == reading
                || romaji_to_hiragana_with_options(raw, romaji_options_from_config(&self.config))
                    == reading)
        {
            let preferred = EnglishDetector.is_english(raw) || matches!(raw, "ai" | "ui");
            if preferred || (2..=5).contains(&raw.len()) {
                let mut position = if preferred { 1 } else { suggestions.len() };
                for spelling in [raw.to_owned(), raw.to_ascii_uppercase()] {
                    if position >= self.config.max_candidates {
                        break;
                    }
                    if let Some(index) = suggestions
                        .iter()
                        .position(|(surface, _)| surface == &spelling)
                    {
                        if index < position {
                            continue;
                        }
                        suggestions.remove(index);
                    }
                    suggestions.insert(position, (spelling, reading.clone()));
                    position += 1;
                }
                suggestions.truncate(self.config.max_candidates);
            }
        }
        // English-shaped words still convert: `ime` offers いめ and イメ right
        // after the raw and acronym spellings.
        if let Some(kana) = romaji_kana_form(&reading, romaji_options_from_config(&self.config)) {
            let mut position = RESERVED_LEADING_CANDIDATES.min(suggestions.len());
            for surface in [kana.clone(), hira_to_kata(&kana)] {
                if suggestions.iter().any(|(existing, _)| existing == &surface) {
                    continue;
                }
                if position >= self.config.max_candidates {
                    break;
                }
                suggestions.insert(position, (surface, reading.clone()));
                position += 1;
            }
            suggestions.truncate(self.config.max_candidates);
        }
        self.prioritize_special(view, &mut suggestions, self.config.max_candidates);
        suggestions.retain(|(surface, _)| !is_bogus_based_number_kana(&reading, surface));
        suggestions
    }

    fn selection_candidate_cap(&self) -> usize {
        self.config.max_candidates
    }

    /// Keep exact options ahead of prefix completions and the bounded n-best
    /// list. A date follows the ordinary conversion even in a crowded dictionary.
    fn prioritize_special(
        &self,
        view: &SessionView,
        suggestions: &mut Vec<(String, String)>,
        limit: usize,
    ) {
        let Some(first) = self.special_candidates.first() else {
            return;
        };
        let live_date = view.mode == SessionMode::LiveComposing
            && DATE_TIME_READINGS.contains(&view.reading.as_str());
        let raw_command = first.reading == view.raw_ascii
            && first.reading != view.reading
            && first.reading.is_ascii();
        let based_number_command = is_based_number_key(&first.reading);
        let leading = if live_date {
            2
        } else if (raw_command || based_number_command) && view.mode == SessionMode::Selecting {
            0
        } else {
            1
        };
        let mut position = suggestions.len().min(leading);
        for entry in &self.special_candidates {
            if let Some(index) = suggestions
                .iter()
                .position(|(value, _)| *value == entry.surface)
            {
                if index < position {
                    suggestions[index].1.clone_from(&entry.reading);
                    continue;
                }
                suggestions.remove(index);
            }
            suggestions.insert(position, (entry.surface.clone(), entry.reading.clone()));
            position += 1;
        }
        // A kana-composed command must still offer its literal ASCII spelling.
        if raw_command {
            suggestions.retain(|(value, _)| value != &first.reading);
            suggestions.insert(
                position.min(suggestions.len()),
                (first.reading.clone(), first.reading.clone()),
            );
        }
        suggestions.truncate(limit);
    }

    fn record_commit(&mut self, reading: &str, text: &str, was_corrected: bool) {
        if self.is_sensitive() {
            return;
        }
        let Some(context) = self.context.as_mut() else {
            return;
        };
        if let Err(error) = context.record_commit(reading, text, was_corrected) {
            warn_once(|| format!("history write failed ({error}); continuing without learning"));
            return;
        }
        let surface = text.trim();
        let reading = kotoha_context::history::normalize_reading(reading);
        if surface.is_empty() || reading.is_empty() {
            return;
        }
        if self.config.enable_auto_learning
            && context.history_enabled()
            && !kotoha_context::convenience::is_generated_conversion(&reading, surface)
        {
            if let Some(previous) = self.previous_transition_surface.as_deref()
                && context
                    .history()
                    .predict_next_words(previous, &reading, context.app_domain(), 16)
                    .is_ok_and(|candidates| {
                        candidates.iter().any(|candidate| {
                            candidate.reading == reading && candidate.surface == surface
                        })
                    })
            {
                // Observe transitions accepted by the history store's learning filters.
                self.embedding
                    .observe_transition(previous, &reading, surface);
            }
            self.previous_transition_surface = (!surface
                .ends_with(['。', '！', '？', '.', '!', '?'])
                && surface.chars().count() <= context.max_context_chars())
            .then(|| surface.to_owned());
        } else {
            self.previous_transition_surface = None;
        }
        if !kotoha_context::convenience::is_generated_conversion(&reading, surface) {
            self.append_previous_committed_surface(surface);
        }
    }

    // Write directly to HistoryDb so segment learning does not teach bogus
    // transitions from the whole sentence or between adjacent segments.
    fn record_segment_commit(
        &mut self,
        reading: &str,
        text: &str,
        left_context: &str,
        was_corrected: bool,
    ) {
        if self.is_sensitive() || !self.config.enable_auto_learning {
            return;
        }
        let Some(context) = self.context.as_mut() else {
            return;
        };
        if !context.history_enabled()
            || kotoha_context::convenience::is_generated_conversion(reading, text)
        {
            return;
        }
        let domain = context.app_domain();
        if let Err(error) = context
            .history_mut()
            .record_commit(reading, text, domain, left_context, was_corrected)
        {
            warn_once(|| format!("history write failed ({error}); continuing without learning"));
        }
    }

    fn decorated_view(&mut self) -> SessionView {
        self.candidate_view().0
    }

    // Carries the readings for live suggestions and for context predictions
    // appended to the focused segment's candidates during selection.
    fn candidate_view(&mut self) -> (SessionView, Vec<(String, String)>) {
        let mut view = self.live.view();
        let candidate_cap = self.selection_candidate_cap();
        let mut trusted = Vec::new();
        let mut predictions = self.build_live_suggestions(&view, &mut trusted);
        let source_cursor = view.cursor_char;
        let cursor_at_end = source_cursor >= view.display_text.chars().count();
        if let Some(presentation) = self.active_presentation(view.revision) {
            apply_neural_presentation(
                &mut view,
                presentation,
                &self.whole_candidates,
                candidate_cap,
            );
            retarget_cursor_after_rewrite(&mut view, cursor_at_end, source_cursor);
        }
        if view.mode == SessionMode::LiveComposing {
            let candidates = predictions
                .iter()
                .map(|(surface, _)| surface.clone())
                .collect();
            if self.composition_style == CompositionStyle::Mozc {
                let mapped_cursor = reading_cursor_for_surface_cursor(&view);
                apply_mozc_live_view(&mut view, candidates, mapped_cursor);
                let display_chars = view.display_text.chars().count();
                view.cursor_char = if cursor_at_end {
                    display_chars
                } else {
                    mapped_cursor.min(display_chars)
                };
            } else {
                view.candidates = candidates;
            }
        }
        let romaji_options = romaji_options_from_config(&self.config);
        if let Some(script) = self
            .script_override
            .filter(|script| script.revision == view.revision)
        {
            let rewritten_cursor = view.cursor_char;
            let cursor_changed = apply_script_override(&mut view, script, romaji_options);
            if !cursor_changed {
                retarget_cursor_after_rewrite(&mut view, cursor_at_end, rewritten_cursor);
            }
        } else if !self.segment_script_overrides.is_empty() {
            apply_segment_script_overrides(&mut view, &self.segment_script_overrides);
        }
        view.candidates
            .retain(|candidate| !is_bogus_based_number_kana(&view.reading, candidate));
        view.candidates.truncate(candidate_cap);
        // Only offer a continuation of the complete reading. Selecting a live
        // candidate discards pending romaji, so Tab must leave those keys alone.
        view.tab_completion = if view.mode == SessionMode::LiveComposing
            && self.config.enable_tab_completion
            && !self.is_sensitive()
            && !self.has_script_override(view.revision)
            && cursor_at_end
            && view.pending_romaji.is_empty()
            && !view.reading.is_empty()
        {
            let visible = predictions.iter().zip(&view.candidates).filter_map(
                |((surface, reading), candidate)| {
                    (surface == candidate
                        && surface != &view.display_text
                        && reading.len() > view.reading.len()
                        && reading.starts_with(&view.reading))
                    .then_some((surface, reading))
                },
            );
            // In Mozc mode the preedit is kana. The first popup entry carries
            // its conversion, which can itself be a prefix (e.g. 東京 → 東京駅).
            let converted = view
                .candidates
                .first()
                .filter(|_| self.composition_style == CompositionStyle::Mozc);
            visible
                .filter_map(|(surface, reading)| {
                    let rank = if surface.starts_with(&view.display_text) {
                        0
                    } else if converted
                        .is_some_and(|base| !base.is_empty() && surface.starts_with(base))
                    {
                        1
                    } else if trusted.contains(surface) {
                        2
                    } else if view.display_text == view.reading
                        && view.reading.chars().count() >= 3
                        && reading[view.reading.len()..].chars().count() == 1
                        && surface.chars().count() >= 2
                        && surface.chars().all(|ch| ('一'..='鿿').contains(&ch))
                        && self.dict.exact_lookup(&view.reading).is_empty()
                    {
                        // An incomplete kana stem with no exact dictionary entry.
                        3
                    } else {
                        return None;
                    };
                    Some((rank, surface))
                })
                .min_by_key(|(rank, _)| *rank)
                .map(|(_, surface)| surface.clone())
        } else {
            None
        };
        if view.mode == SessionMode::Selecting
            && !self.has_script_override(view.revision)
            && view.candidates.len() < candidate_cap
            && self
                .active_presentation(view.revision)
                .is_none_or(|item| item.live_suggestions.is_none())
        {
            // Keep the prediction input stable while the user cycles through candidates.
            let primary = self
                .initial_selection_surface
                .as_deref()
                .unwrap_or(&view.display_text);
            for prediction in self.context_predictions(&view.reading, primary) {
                if view.candidates.contains(&prediction.0) {
                    continue;
                }
                view.candidates.push(prediction.0.clone());
                predictions.push(prediction);
                if view.candidates.len() == candidate_cap {
                    break;
                }
            }
            if let Some((surface, _)) = self
                .selected_context_prediction
                .as_ref()
                .filter(|item| predictions.contains(item))
            {
                show_whole_surface(&mut view, surface);
                view.cursor_char = view.display_text.chars().count();
            }
        }
        if view.mode == SessionMode::Selecting && self.active_presentation(view.revision).is_none()
        {
            if !self.has_script_override(view.revision)
                && let Some(surface) = view
                    .segments
                    .get(view.focused_segment)
                    .map(|segment| segment.surface.as_str())
                    .filter(|surface| {
                        !surface.is_empty()
                            && surface.is_ascii()
                            && !view.candidates.iter().any(|candidate| candidate == surface)
                    })
            {
                view.candidates.insert(0, surface.to_owned());
                view.candidates.truncate(candidate_cap);
            }
            let target_reading = view
                .segments
                .get(view.focused_segment)
                .map(|segment| segment.reading.as_str())
                .unwrap_or(&view.reading);
            ensure_tail_hiragana_candidate(&mut view.candidates, target_reading, candidate_cap);
        }
        view.cursor_char = view.cursor_char.min(view.display_text.chars().count());
        (view, predictions)
    }

    /// The preview the user is looking at for this revision, if any. Anything
    /// that moves the composition advances the revision and retires it.
    fn active_presentation(&self, revision: u64) -> Option<&NeuralPresentation> {
        self.neural_presentation
            .as_ref()
            .filter(|presentation| presentation.revision == revision)
    }
}

const DATE_TIME_ENTRY_COST: i16 = 7_000;
const DATE_TIME_READINGS: [&str; 7] = [
    "きょう",
    "あした",
    "きのう",
    "いま",
    "ことし",
    "らいねん",
    "きょねん",
];

#[cfg(unix)]
#[repr(C)]
struct CTm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

#[cfg(unix)]
unsafe extern "C" {
    fn time(timep: *mut c_long) -> c_long;
    fn localtime_r(timep: *const c_long, result: *mut CTm) -> *mut CTm;
}

#[cfg(unix)]
fn local_date_time(offset_seconds: i64) -> Option<(i32, u32, u32, u32, u32)> {
    let now = unsafe { time(ptr::null_mut()) }.checked_add(offset_seconds)?;
    let mut tm = MaybeUninit::<CTm>::zeroed();
    if unsafe { localtime_r(&now, tm.as_mut_ptr()) }.is_null() {
        return None;
    }
    let tm = unsafe { tm.assume_init() };
    Some((
        tm.tm_year + 1900,
        u32::try_from(tm.tm_mon + 1).ok()?,
        u32::try_from(tm.tm_mday).ok()?,
        u32::try_from(tm.tm_hour).ok()?,
        u32::try_from(tm.tm_min).ok()?,
    ))
}

#[cfg(windows)]
#[repr(C)]
struct CTm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
}

#[cfg(windows)]
unsafe extern "C" {
    // The Windows CRT headers map time_t to the 64-bit entry points.
    #[link_name = "_time64"]
    fn time(timep: *mut i64) -> i64;
    #[link_name = "_localtime64_s"]
    fn localtime_s(result: *mut CTm, timep: *const i64) -> c_int;
}

#[cfg(windows)]
fn local_date_time(offset_seconds: i64) -> Option<(i32, u32, u32, u32, u32)> {
    let now = unsafe { time(ptr::null_mut()) }.checked_add(offset_seconds)?;
    let mut tm = MaybeUninit::<CTm>::zeroed();
    if unsafe { localtime_s(tm.as_mut_ptr(), &now) } != 0 {
        return None;
    }
    let tm = unsafe { tm.assume_init() };
    Some((
        tm.tm_year + 1900,
        u32::try_from(tm.tm_mon + 1).ok()?,
        u32::try_from(tm.tm_mday).ok()?,
        u32::try_from(tm.tm_hour).ok()?,
        u32::try_from(tm.tm_min).ok()?,
    ))
}

#[cfg(not(any(unix, windows)))]
fn local_date_time(_offset_seconds: i64) -> Option<(i32, u32, u32, u32, u32)> {
    None
}

fn leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap_year(year) => 29,
        2 => 28,
        _ => 30,
    }
}

fn next_day(year: i32, month: u32, day: u32) -> (i32, u32, u32) {
    if day < days_in_month(year, month) {
        (year, month, day + 1)
    } else if month < 12 {
        (year, month + 1, 1)
    } else {
        (year + 1, 1, 1)
    }
}

fn previous_day(year: i32, month: u32, day: u32) -> (i32, u32, u32) {
    if day > 1 {
        (year, month, day - 1)
    } else if month > 1 {
        let month = month - 1;
        (year, month, days_in_month(year, month))
    } else {
        (year - 1, 12, 31)
    }
}

fn reiwa_year(year: i32) -> Option<String> {
    if year < 2019 {
        return None;
    }
    let reiwa = year - 2018;
    Some(if reiwa == 1 {
        "元年".to_owned()
    } else {
        format!("{reiwa}年")
    })
}

fn date_candidates(candidates: &mut Vec<String>, year: i32, month: u32, day: u32, era: bool) {
    push_unique(candidates, format!("{year:04}/{month:02}/{day:02}"));
    push_unique(candidates, format!("{year}年{month}月{day}日"));
    if era && let Some(reiwa) = reiwa_year(year) {
        push_unique(candidates, format!("令和{reiwa}{month}月{day}日"));
    }
}

fn year_candidates(candidates: &mut Vec<String>, year: i32) {
    push_unique(candidates, format!("{year}年"));
    if let Some(reiwa) = reiwa_year(year) {
        push_unique(candidates, format!("令和{reiwa}"));
    }
}

fn date_time_candidates_for(
    reading: &str,
    year: i32,
    month: u32,
    day: u32,
    hour: u32,
    minute: u32,
) -> Vec<String> {
    let mut candidates = Vec::new();
    match reading {
        "きょう" => date_candidates(&mut candidates, year, month, day, true),
        "あした" => {
            let (year, month, day) = next_day(year, month, day);
            date_candidates(&mut candidates, year, month, day, false);
        }
        "きのう" => {
            let (year, month, day) = previous_day(year, month, day);
            date_candidates(&mut candidates, year, month, day, false);
        }
        "いま" => {
            push_unique(&mut candidates, format!("{hour:02}:{minute:02}"));
            push_unique(&mut candidates, format!("{hour}時{minute:02}分"));
        }
        "ことし" => year_candidates(&mut candidates, year),
        "らいねん" => year_candidates(&mut candidates, year + 1),
        "きょねん" => year_candidates(&mut candidates, year - 1),
        _ => {}
    }
    candidates
}

fn date_time_dynamic_entries() -> Vec<DynamicEntry> {
    let Some((year, month, day, hour, minute)) = local_date_time(0) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for reading in DATE_TIME_READINGS {
        for surface in date_time_candidates_for(reading, year, month, day, hour, minute) {
            entries.push(DynamicEntry {
                reading: reading.to_owned(),
                surface,
                lid: 0,
                rid: 0,
                cost: DATE_TIME_ENTRY_COST,
            });
        }
    }
    entries
}

/// The compiled dictionary merged with the runtime context tiers, so the
/// lattice sees domain vocabulary and learned history without a rebuild.
struct ContextLexicon<'a> {
    dict: &'a CompiledDict,
    snapshot: &'a ContextSnapshot,
    date_entries: Vec<DynamicEntry>,
}

impl<'a> ContextLexicon<'a> {
    fn new_with_datetime(
        dict: &'a CompiledDict,
        snapshot: &'a ContextSnapshot,
        enable_datetime_candidates: bool,
    ) -> Self {
        Self {
            dict,
            snapshot,
            date_entries: if enable_datetime_candidates {
                date_time_dynamic_entries()
            } else {
                Vec::new()
            },
        }
    }

    #[cfg(feature = "neural")]
    fn has_runtime_entries_for(&self, reading: &str) -> bool {
        !self.snapshot.history_boosts.is_empty()
            || self
                .snapshot
                .dynamic_entries
                .iter()
                .chain(&self.date_entries)
                .any(|entry| !entry.reading.is_empty() && reading.contains(&entry.reading))
    }
}

impl Lexicon for ContextLexicon<'_> {
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, kotoha_core::EntryRef<'a>),
    {
        let boosts = &self.snapshot.history_boosts;
        self.dict.for_each_prefix_match(reading, |len, entry| {
            let cost = match boost_for(boosts, &reading[..len], entry.surface) {
                Some(delta) => adjusted_cost(entry.cost, delta),
                None => entry.cost,
            };
            f(
                len,
                kotoha_core::EntryRef {
                    surface: entry.surface,
                    lid: entry.lid,
                    rid: entry.rid,
                    cost,
                },
            );
        });
        for entry in &self.snapshot.dynamic_entries {
            if !entry.reading.is_empty() && reading.starts_with(entry.reading.as_str()) {
                f(
                    entry.reading.len(),
                    kotoha_core::EntryRef {
                        surface: &entry.surface,
                        lid: entry.lid,
                        rid: entry.rid,
                        cost: entry.cost,
                    },
                );
            }
        }
        // Only offer datetime values for standalone readings so particles do not
        // get glued onto formatted dates (e.g. きょうは -> 2026/12/20は).
        for entry in &self.date_entries {
            if !entry.reading.is_empty() && reading == entry.reading.as_str() {
                f(
                    entry.reading.len(),
                    kotoha_core::EntryRef {
                        surface: &entry.surface,
                        lid: entry.lid,
                        rid: entry.rid,
                        cost: entry.cost,
                    },
                );
            }
        }
    }

    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        self.dict.connection_cost(left_rid, right_lid)
    }

    fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.dict.boundary_prefix_cost(lid)
    }

    fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.dict.boundary_suffix_cost(rid)
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        self.dict.is_segment_boundary(left_rid, right_lid)
    }
}

fn boost_for(boosts: &HistoryBoosts, reading: &str, surface: &str) -> Option<i32> {
    if boosts.is_empty() {
        return None;
    }
    if let Some((_, delta)) = boosts.iter().find(|((stored, surface_stored), _)| {
        stored.as_str() == reading && surface_stored == surface
    }) {
        return Some(*delta);
    }
    if reading
        .chars()
        .any(|ch| ('\u{30a1}'..='\u{30ff}').contains(&ch))
    {
        let hiragana = kata_to_hira(reading);
        return boosts
            .iter()
            .find(|((stored, surface_stored), _)| {
                stored.as_str() == hiragana && surface_stored == surface
            })
            .map(|(_, delta)| *delta);
    }
    None
}

fn adjusted_cost(cost: i16, delta: i32) -> i16 {
    i16::try_from((i32::from(cost) + delta).clamp(i32::from(i16::MIN), i32::from(i16::MAX)))
        .unwrap_or(cost)
}

fn warn(message: impl std::fmt::Display) {
    eprintln!("kotoha-ffi: {message}");
}

fn warn_once(message: impl FnOnce() -> String) {
    if !LOGGED_CONTEXT_FAILURE.swap(true, Ordering::Relaxed) {
        warn(message());
    }
}

fn env_lookup(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

fn default_config_with_env() -> KotohaConfig {
    KotohaConfig::default()
        .with_env_overrides(env_lookup)
        .expand_home(env_lookup)
}

fn configure_context(
    context: &mut ContextManager,
    config: &KotohaConfig,
    previous: Option<&KotohaConfig>,
) {
    context.set_clipboard_enabled(config.enable_clipboard_rag);
    context.set_history_enabled(config.enable_history);
    context.set_auto_learning_enabled(config.enable_auto_learning);
    context.set_special_dict_options(SpecialDictOptions {
        seiyuu_aliases: config.enable_seiyuu_aliases,
        slang_conversions: config.enable_slang_conversions,
        otaku_correction: config.enable_otaku_correction,
    });
    context.set_convenience_conversions_enabled(config.enable_convenience_conversions);
    let user_dict = config.user_dict_path(env_lookup);
    if previous.is_none_or(|old| old.user_dict_path(env_lookup) != user_dict) {
        if let Some(path) = user_dict {
            if let Err(error) = context.load_user_dict(&path) {
                warn(format_args!("could not load user dictionary: {error}"));
            }
        } else {
            context.set_user_dict(UserDict::default());
        }
    }
    if previous.is_none_or(|old| old.enable_ai_model_aliases != config.enable_ai_model_aliases) {
        // The engine schedules the fetch. Sessions only read the resulting cache.
        context.configure_model_aliases(
            config.enable_ai_model_aliases,
            kotoha_config::ai_models_cache_path(env_lookup),
            false,
        );
    }
}

fn refresh_model_catalog(config: &KotohaConfig) {
    if config.auto_fetch_ai_models
        && let Some(path) = kotoha_config::ai_models_cache_path(env_lookup)
    {
        spawn_background_refresh_if_stale(path);
    }
}

/// `KOTOHA_HISTORY_DB`, then the configuration file, else
/// `$XDG_DATA_HOME/kotoha/history.db`, else `~/.local/share/kotoha/history.db`.
/// `None` keeps the history in RAM.
#[cfg(test)]
fn resolve_history_path_from(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    KotohaConfig::from_lookup(&lookup).history_path(lookup)
}

/// Opens the history database, degrading to an in-memory one so a read-only
/// home directory can never break input.
fn open_context(history_path: Option<&Path>) -> Option<ContextManager> {
    if let Some(path) = history_path {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            warn(format_args!(
                "history directory {} is unusable ({error}); keeping history in RAM",
                parent.display()
            ));
            return ContextManager::in_memory().ok();
        }
        match ContextManager::open(path) {
            Ok(context) => return Some(context),
            Err(error) => warn(format_args!(
                "history database {} is unusable ({error}); keeping history in RAM",
                path.display()
            )),
        }
    }
    ContextManager::in_memory().ok()
}

#[cfg(feature = "neural")]
fn looks_like_gguf(path: &Path) -> bool {
    let mut magic = [0_u8; 4];
    match File::open(path) {
        Ok(mut file) => file.read_exact(&mut magic).is_ok() && &magic == b"GGUF",
        Err(_) => false,
    }
}

fn valid_neural_reading(reading: &str) -> bool {
    !reading.is_empty() && reading.chars().nth(MAX_NATIVE_NEURAL_CHARS).is_none()
}

/// Shortest kana readings are almost always a single dictionary word, so there
/// is nothing for a context-free neural surface to add to them.
const MAX_EXACT_KANA_WORD_CHARS: usize = 4;

fn has_pending_fragment(reading: &str, surface: &str) -> bool {
    short_live_kana_reading(reading)
        && surface
            .strip_prefix(reading)
            .is_some_and(kotoha_core::romaji::is_pending_romaji)
}

fn is_hiragana_reading(reading: &str) -> bool {
    !reading.is_empty()
        && reading
            .chars()
            .all(|ch| ('\u{3041}'..='\u{3096}').contains(&ch))
}

#[cfg(feature = "neural")]
fn infer_surface(
    engine: &WorkerEngine,
    lexicon: &ContextLexicon<'_>,
    input: PromptInput<'_>,
    format: PromptFormat,
    max_context_chars: usize,
) -> kotoha_neural::Result<String> {
    match engine {
        WorkerEngine::Kotoha(native) => {
            let dag = Lattice::extract_dag(lexicon, input.reading, ConvertOptions::default());
            let pruned = dag.prune(180, 12_000, &[]);
            let context = truncate_tail(input.context, max_context_chars);
            let conversion = native
                .lock()
                .map_err(|_| NeuralError::Native("neural engine lock is poisoned".into()))?
                .0
                .convert(&pruned, &context, input.app_domain, 1)?;
            Ok(conversion
                .candidates
                .into_iter()
                .next()
                .map(|c| c.surface)
                .unwrap_or_default())
        }
        WorkerEngine::Llama(llama) => {
            let mut llama = llama
                .lock()
                .map_err(|_| NeuralError::Native("neural engine lock is poisoned".into()))?;
            let mut converter = SpeculativeConverter::new(&mut llama, lexicon, format)
                .with_max_rounds(NEURAL_MAX_ROUNDS)
                .with_max_context_chars(max_context_chars);
            if lexicon.has_runtime_entries_for(input.reading) {
                converter = converter.without_conversion_cache();
            }
            converter
                .convert_with_metadata(input, format, &ConvertOptions::default())
                .map(|conversion| conversion.surface)
        }
    }
}

/// Loads the optional neural rescorer. Any failure is logged and degrades to
/// pure Rust-Mozc conversion.
#[cfg(feature = "neural")]
fn load_neural(config: &KotohaConfig) -> Option<Arc<WorkerEngine>> {
    if !config.enable_neural {
        return None;
    }
    let path = config.resolve_model_path(env_lookup)?;
    if !path.is_file() {
        warn(format_args!(
            "model {} is not a file; continuing without the neural rescorer",
            path.display()
        ));
        return None;
    }
    if !looks_like_gguf(&path) {
        warn(format_args!(
            "model {} is not a GGUF file; continuing without the neural rescorer",
            path.display()
        ));
        return None;
    }
    let mut engine_config = LlamaEngineConfig::new(path.clone());
    engine_config.n_gpu_layers = config.ngl;
    engine_config.n_threads = config.threads.max(1);
    match AnyNeuralEngine::open(engine_config) {
        Ok(AnyNeuralEngine::Kotoha(native)) => Some(Arc::new(WorkerEngine::Kotoha(Mutex::new(
            WorkerNative(native),
        )))),
        Ok(AnyNeuralEngine::Llama(llama)) => Some(Arc::new(WorkerEngine::Llama(Mutex::new(llama)))),
        Err(error) => {
            warn(format_args!(
                "failed to load {} ({error}); continuing without the neural rescorer",
                path.display()
            ));
            None
        }
    }
}

#[cfg(not(feature = "neural"))]
fn load_neural(_config: &KotohaConfig) -> Option<Arc<WorkerEngine>> {
    None
}

fn is_based_number_key(key: &str) -> bool {
    key.starts_with("0x") || key.starts_with("0X") || key.starts_with("0b") || key.starts_with("0B")
}

fn is_valid_based_number(key: &str) -> bool {
    if let Some(rest) = key.strip_prefix("0x").or_else(|| key.strip_prefix("0X")) {
        !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_hexdigit())
    } else if let Some(rest) = key.strip_prefix("0b").or_else(|| key.strip_prefix("0B")) {
        !rest.is_empty() && rest.bytes().all(|byte| byte == b'0' || byte == b'1')
    } else {
        false
    }
}

fn is_bogus_based_number_kana(reading: &str, candidate: &str) -> bool {
    is_valid_based_number(reading)
        && candidate != reading
        && is_based_number_key(candidate)
        && candidate
            .chars()
            .any(|ch| ('\u{3041}'..='\u{30ff}').contains(&ch))
}

fn push_unique(candidates: &mut Vec<String>, candidate: String) {
    if !candidate.is_empty() && !candidates.iter().any(|existing| existing == &candidate) {
        candidates.push(candidate);
    }
}

/// The kana reading of an ASCII composition, ignoring English-span detection,
/// so `ime` still converts to いめ. `None` when nothing would change.
fn romaji_kana_form(reading: &str, options: RomajiOptions) -> Option<String> {
    if !reading.bytes().any(|byte| byte.is_ascii_alphabetic()) || is_valid_based_number(reading) {
        return None;
    }
    let kana = romaji_to_hiragana_with_options(
        reading,
        RomajiOptions {
            auto_english_mix: false,
            ..options
        },
    );
    (kana != reading && kana.bytes().any(|byte| !byte.is_ascii())).then_some(kana)
}

/// Appends the dictionary and script spellings of a segment's kana reading.
fn push_kana_candidates(lexicon: &dyn Lexicon, candidates: &mut Vec<String>, kana: &str) {
    if !kana.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        for path in Lattice::new().convert_nbest(lexicon, kana, 8, ConvertOptions::default()) {
            push_unique(candidates, path.surface);
        }
    }
    push_unique(candidates, kana.to_owned());
    push_unique(candidates, hira_to_kata(kana));
}

fn ensure_tail_hiragana_candidate(
    candidates: &mut Vec<String>,
    reading: &str,
    max_candidates: usize,
) {
    candidates.truncate(max_candidates);
    let hira = kata_to_hira(reading);
    if hira.is_empty() {
        return;
    }
    // An English-shaped reading survives `kata_to_hira` as ASCII, so the kana
    // has to come from the romaji itself: `ime` is いめ, not `ime`.
    let hira = if hira.bytes().all(|byte| byte.is_ascii()) {
        match romaji_kana_form(reading, RomajiOptions::default()) {
            Some(kana) => kana,
            None => return,
        }
    } else {
        hira
    };
    if candidates.contains(&hira) {
        return;
    }
    if candidates.len() < max_candidates {
        candidates.push(hira.clone());
        if candidates.len() < max_candidates {
            let kata = hira_to_kata(&hira);
            push_unique(candidates, kata);
        }
    } else if max_candidates > RESERVED_LEADING_CANDIDATES {
        candidates[max_candidates - 1] = hira;
    }
}

fn whole_presentation_candidates(
    presentation: &NeuralPresentation,
    whole_candidates: &[String],
    reading: &str,
    max_candidates: usize,
) -> Vec<String> {
    if let Some(suggestions) = &presentation.live_suggestions {
        // The selected index and full reading refer to this exact popup.
        return suggestions
            .iter()
            .take(max_candidates)
            .map(|(surface, _)| surface.clone())
            .collect();
    }
    let mut candidates = vec![presentation.neural_surface.clone()];
    for candidate in whole_candidates {
        push_unique(&mut candidates, candidate.clone());
    }
    ensure_tail_hiragana_candidate(&mut candidates, reading, max_candidates);
    candidates
}

fn retarget_cursor_after_rewrite(view: &mut SessionView, at_end: bool, cursor: usize) {
    let display_chars = view.display_text.chars().count();
    view.cursor_char = if at_end {
        display_chars
    } else {
        cursor.min(display_chars)
    };
}

fn reading_cursor_for_surface_cursor(view: &SessionView) -> usize {
    let target_chars = view.reading.chars().count() + view.pending_romaji.chars().count();
    if view.cursor_char >= view.display_text.chars().count() {
        return target_chars;
    }
    let pending = view.pending_romaji.chars().count();
    let caret = view.cursor_char.saturating_sub(pending);
    let mut surface_cursor = 0;
    let mut reading_cursor = 0;
    for segment in &view.segments {
        let surface_chars = segment.surface.chars().count();
        let reading_chars = segment.reading.chars().count();
        let next_surface = surface_cursor + surface_chars;
        if caret <= next_surface {
            let within = caret.saturating_sub(surface_cursor);
            let mapped_within = within
                .saturating_mul(reading_chars)
                .checked_div(surface_chars)
                .unwrap_or(0);
            return (reading_cursor + mapped_within + pending).min(target_chars);
        }
        surface_cursor = next_surface;
        reading_cursor += reading_chars;
    }
    (reading_cursor + view.pending_romaji.chars().count()).min(target_chars)
}

fn apply_mozc_live_view(view: &mut SessionView, candidates: Vec<String>, cursor: usize) {
    let reading = view.reading.clone();
    view.segments = if reading.is_empty() {
        Vec::new()
    } else {
        vec![kotoha_core::Segment {
            start: 0,
            end: reading.len(),
            surface: reading.clone(),
            reading,
        }]
    };
    view.focused_segment = 0;
    view.candidates = candidates;
    let mut display = view.reading.clone();
    let before = cursor.saturating_sub(view.pending_romaji.chars().count());
    let offset = display
        .char_indices()
        .nth(before)
        .map_or(display.len(), |(i, _)| i);
    display.insert_str(offset, &view.pending_romaji);
    view.display_text = display;
}

fn width_source(segment: &kotoha_core::Segment) -> &str {
    if !segment.surface.is_empty() && segment.surface.is_ascii() {
        &segment.surface
    } else {
        &segment.reading
    }
}

fn script_surface(kind: u8, segment: &kotoha_core::Segment) -> String {
    match kind {
        0 => kata_to_hira(&segment.reading),
        1 => hira_to_kata(&segment.reading),
        2 => to_halfwidth(&hira_to_kata(&segment.reading)),
        3 => to_fullwidth(width_source(segment)),
        4 => to_halfwidth(width_source(segment)),
        _ => segment.surface.clone(),
    }
}

fn script_text(kind: u8, text: &str) -> String {
    match kind {
        0 => kata_to_hira(text),
        1 => hira_to_kata(text),
        2 => to_halfwidth(&hira_to_kata(text)),
        3 => to_fullwidth(text),
        4 => to_halfwidth(text),
        _ => text.to_owned(),
    }
}

fn pending_segment_position(view: &SessionView) -> Option<(usize, usize)> {
    let pending_chars = view.pending_romaji.chars().count();
    if pending_chars == 0 {
        return None;
    }
    let before_pending = view.cursor_char.saturating_sub(pending_chars);
    let mut consumed = 0;
    for (index, segment) in view.segments.iter().enumerate() {
        let len = segment.surface.chars().count();
        if before_pending < consumed + len {
            return Some((index, before_pending - consumed));
        }
        consumed += len;
    }
    Some((view.segments.len(), 0))
}

fn apply_script_override(
    view: &mut SessionView,
    script: ScriptOverride,
    romaji_options: RomajiOptions,
) -> bool {
    if view.mode == SessionMode::Direct || (view.reading.is_empty() && view.raw_ascii.is_empty()) {
        return false;
    }
    if matches!(script.kind, 3 | 4)
        && (script.scope == ScriptScope::Whole || view.segments.len() == 1)
        && !view.raw_ascii.is_empty()
    {
        let converted = script_text(script.kind, &view.raw_ascii);
        view.segments = vec![kotoha_core::Segment {
            start: 0,
            end: view.reading.len(),
            reading: view.reading.clone(),
            surface: converted.clone(),
        }];
        view.focused_segment = 0;
        view.pending_romaji.clear();
        view.display_text = converted;
        view.cursor_char = view.display_text.chars().count();
        return true;
    }
    let pending_pos = pending_segment_position(view);
    for (index, segment) in view.segments.iter_mut().enumerate() {
        if script.scope == ScriptScope::Whole || index == view.focused_segment {
            segment.surface = script_surface(script.kind, segment);
        }
    }
    let pending_raw = view.pending_romaji.clone();
    let (pending_display, flushed) = if !pending_raw.is_empty() && script.kind <= 2 {
        let kana = romaji_to_hiragana_with_options(&pending_raw, romaji_options);
        if !kana.is_empty() && kana != pending_raw {
            (script_text(script.kind, &kana), true)
        } else {
            (pending_raw.clone(), false)
        }
    } else {
        (pending_raw.clone(), false)
    };
    let mut display = String::new();
    let mut cursor_char = None;
    for (index, segment) in view.segments.iter().enumerate() {
        if let Some((seg_idx, within)) = pending_pos
            && seg_idx == index
        {
            let byte_offset = segment
                .surface
                .char_indices()
                .nth(within)
                .map_or(segment.surface.len(), |(i, _)| i);
            display.push_str(&segment.surface[..byte_offset]);
            display.push_str(&pending_display);
            cursor_char = Some(display.chars().count());
            display.push_str(&segment.surface[byte_offset..]);
        } else {
            display.push_str(&segment.surface);
        }
    }
    if let Some((seg_idx, _)) = pending_pos
        && seg_idx >= view.segments.len()
    {
        display.push_str(&pending_display);
        cursor_char = Some(display.chars().count());
    }
    if flushed {
        view.pending_romaji.clear();
    }
    view.display_text = display;
    if let Some(cursor) = cursor_char {
        view.cursor_char = cursor;
        return true;
    }
    false
}

fn apply_segment_script_overrides(view: &mut SessionView, overrides: &[SegmentScriptOverride]) {
    let mut applied = false;
    for entry in overrides {
        if entry.revision != view.revision {
            continue;
        }
        if matches!(entry.kind, 3 | 4) && view.segments.len() == 1 && !view.raw_ascii.is_empty() {
            let converted = script_text(entry.kind, &view.raw_ascii);
            view.segments[0].surface = converted.clone();
            view.pending_romaji.clear();
            view.display_text = converted;
            view.cursor_char = view.display_text.chars().count();
            return;
        }
        if let Some(segment) = view
            .segments
            .iter_mut()
            .find(|segment| segment.start == entry.start && segment.end == entry.end)
        {
            segment.surface = script_surface(entry.kind, segment);
            applied = true;
        }
    }
    if applied {
        let mut display: String = view
            .segments
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect();
        display.push_str(&view.pending_romaji);
        view.display_text = display;
    }
}

/// Presents a differing whole-composition neural surface as one segment while
/// keeping the candidate list whole-sentence-only. Segment candidates are never
/// mixed into this list; moving segments drops the presentation and returns to
/// the lattice's per-segment candidates.
fn apply_neural_presentation(
    view: &mut SessionView,
    presentation: &NeuralPresentation,
    whole_candidates: &[String],
    max_candidates: usize,
) {
    show_whole_surface(view, &presentation.surface);
    view.candidates = whole_presentation_candidates(
        presentation,
        whole_candidates,
        &view.reading,
        max_candidates,
    );
}

fn show_whole_surface(view: &mut SessionView, surface: &str) {
    let mut display = surface.to_owned();
    display.push_str(&view.pending_romaji);
    view.segments = vec![kotoha_core::Segment {
        start: 0,
        end: view.reading.len(),
        reading: view.reading.clone(),
        surface: surface.to_owned(),
    }];
    view.focused_segment = 0;
    view.display_text = display;
}

fn active_display_text(view: &SessionView) -> String {
    replace_pending(view, "")
}

// Pending keys sit immediately before the caret, including during edits
// with an existing suffix to its right.
fn replace_pending(view: &SessionView, replacement: &str) -> String {
    let mut text = view.display_text.clone();
    if !view.pending_romaji.is_empty() {
        let end = text
            .char_indices()
            .nth(view.cursor_char)
            .map_or(text.len(), |(i, _)| i);
        if let Some(prefix) = text[..end].strip_suffix(&view.pending_romaji) {
            text.replace_range(prefix.len()..end, replacement);
        }
    }
    text
}

fn candidate_index(view: &SessionView) -> Option<usize> {
    let segment = view.segments.get(view.focused_segment)?;
    view.candidates
        .iter()
        .position(|candidate| candidate == &segment.surface)
}

#[derive(Serialize)]
struct SessionViewPayload<'a> {
    #[serde(flatten)]
    view: &'a SessionView,
    passthrough: bool,
    composing: bool,
    is_password_field: bool,
    candidate_index: Option<usize>,
    runtime_prefs: RuntimePrefsPayload,
}

#[derive(Serialize)]
struct RuntimePrefsPayload {
    auto_commit_on_candidate_pick: bool,
    auto_commit_on_sentence_end: bool,
    auto_commit_on_focus_out: bool,
    shift_space_fullwidth: bool,
    max_candidates: usize,
}

fn view_json(session: &mut KotohaSession, passthrough: bool) -> serde_json::Result<String> {
    let view = if passthrough {
        LiveSession::new().view()
    } else {
        session.maybe_apply_delayed_live_conversion();
        session.decorated_view()
    };
    let config = &session.config;
    serde_json::to_string(&SessionViewPayload {
        view: &view,
        passthrough,
        composing: view.mode != SessionMode::Direct,
        is_password_field: session.is_passthrough_focus(),
        candidate_index: if view.mode == SessionMode::LiveComposing {
            None
        } else {
            candidate_index(&view)
        },
        runtime_prefs: RuntimePrefsPayload {
            auto_commit_on_candidate_pick: config.auto_commit_on_candidate_pick,
            auto_commit_on_sentence_end: config.auto_commit_on_sentence_end,
            auto_commit_on_focus_out: config.auto_commit_on_focus_out,
            shift_space_fullwidth: config.shift_space_fullwidth,
            max_candidates: config.max_candidates,
        },
    })
}

fn string_or_null(result: serde_json::Result<String>) -> *mut c_char {
    result
        .ok()
        .and_then(|json| CString::new(json).ok())
        .map_or(ptr::null_mut(), CString::into_raw)
}

fn guard_ptr<T>(function: impl FnOnce() -> *mut T) -> *mut T {
    catch_unwind(AssertUnwindSafe(function)).unwrap_or(ptr::null_mut())
}

fn guard_unit(function: impl FnOnce()) {
    let _ = catch_unwind(AssertUnwindSafe(function));
}

fn guard_bool(function: impl FnOnce() -> bool) -> bool {
    catch_unwind(AssertUnwindSafe(function)).unwrap_or(false)
}

fn c_string_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn set_error(out_err: *mut *mut c_char, message: impl AsRef<str>) {
    if out_err.is_null() {
        return;
    }
    if let Ok(message) = CString::new(message.as_ref()) {
        unsafe {
            *out_err = message.into_raw();
        }
    }
}

fn session_view_response(
    session_ptr: *mut KotohaSession,
    operation: impl FnOnce(&mut KotohaSession),
) -> *mut c_char {
    if session_ptr.is_null() {
        return ptr::null_mut();
    }
    let session = unsafe { &mut *session_ptr };
    session.maybe_reload_config();
    operation(session);
    string_or_null(view_json(session, false))
}

fn passthrough_response(session: &mut KotohaSession) -> *mut c_char {
    session.reset_live();
    string_or_null(view_json(session, true))
}

#[unsafe(no_mangle)]
pub extern "C" fn kotoha_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_engine_new(
    kdict_path: *const c_char,
    out_err: *mut *mut c_char,
) -> *mut KotohaEngine {
    guard_ptr(|| {
        if !out_err.is_null() {
            unsafe {
                *out_err = ptr::null_mut();
            }
        }
        if kdict_path.is_null() {
            set_error(out_err, "dictionary path is null");
            return ptr::null_mut();
        }
        let path = match unsafe { CStr::from_ptr(kdict_path) }.to_str() {
            Ok(path) if !path.is_empty() => path,
            Ok(_) => {
                set_error(out_err, "dictionary path is empty");
                return ptr::null_mut();
            }
            Err(_) => {
                set_error(out_err, "dictionary path is not valid UTF-8");
                return ptr::null_mut();
            }
        };
        let config = KotohaConfig::load();
        let neural = load_neural(&config);
        match KotohaEngine::from_config(Path::new(path), &config, neural) {
            Ok(engine) => Box::into_raw(Box::new(engine)),
            Err(error) => {
                set_error(out_err, error.to_string());
                ptr::null_mut()
            }
        }
    })
}

/// Resolved dictionary location for the frontends: `KOTOHA_DICT_PATH`, then
/// `dict_path` from the configuration file, then the per-user data directory,
/// then `/usr/share/kotoha/mozc.kdict`. The path may not exist; callers check.
#[unsafe(no_mangle)]
pub extern "C" fn kotoha_default_dict_path() -> *mut c_char {
    guard_ptr(|| {
        let path = KotohaConfig::load().resolve_dict_path(env_lookup);
        CString::new(path.to_string_lossy().as_bytes())
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut())
    })
}

/// Resolved live configuration location for frontends and settings UIs.
#[unsafe(no_mangle)]
pub extern "C" fn kotoha_default_config_path() -> *mut c_char {
    guard_ptr(|| {
        let Some(path) = kotoha_config::config_path() else {
            return ptr::null_mut();
        };
        CString::new(path.to_string_lossy().as_bytes())
            .map(CString::into_raw)
            .unwrap_or(ptr::null_mut())
    })
}

/// Forces a configuration reload and returns the updated session view JSON.
/// Mutating session calls also perform this check automatically at most once
/// every 500 ms.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_reload_config(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        if session.is_null() {
            return ptr::null_mut();
        }
        let session = unsafe { &mut *session };
        session.last_config_check = Instant::now();
        session.reload_config();
        string_or_null(view_json(session, false))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_engine_free(engine: *mut KotohaEngine) {
    guard_unit(|| {
        if !engine.is_null() {
            drop(unsafe { Box::from_raw(engine) });
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_new(engine: *const KotohaEngine) -> *mut KotohaSession {
    guard_ptr(|| {
        if engine.is_null() {
            return ptr::null_mut();
        }
        let session = KotohaSession::new(unsafe { &*engine });
        Box::into_raw(Box::new(session))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_free(session: *mut KotohaSession) {
    guard_unit(|| {
        if !session.is_null() {
            drop(unsafe { Box::from_raw(session) });
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_set_context(
    session: *mut KotohaSession,
    app_program: *const c_char,
    surrounding_left: *const c_char,
    is_password: bool,
) {
    guard_unit(|| {
        if session.is_null() {
            return;
        }
        let session = unsafe { &mut *session };
        session.maybe_reload_config();
        let program = c_string_lossy(app_program);
        let left = c_string_lossy(surrounding_left);
        let focus_changed = session.app_program != program;
        let surrounding_changed = session.surrounding_left != left;
        let context_mismatch = !left.is_empty()
            && session
                .previous_committed_surface
                .as_ref()
                .is_some_and(|previous| {
                    let left = left.trim_end_matches([' ', '\t']);
                    !left.ends_with(previous) && !previous.ends_with(left)
                });
        if focus_changed || context_mismatch {
            session.clear_commit_context();
        }
        if focus_changed && !session.app_program.is_empty() {
            session.reset_live();
        }
        session.app_program = program;
        session.surrounding_left = left;
        session.is_password = is_password;
        let program = session.app_program.clone();
        let clipboard_due = session
            .last_clipboard_ingest
            .is_none_or(|last| last.elapsed() >= CLIPBOARD_INGEST_INTERVAL);
        if let Some(context) = session.context.as_mut() {
            context.set_focus(&program, None, Some(&session.surrounding_left), is_password);
            if clipboard_due && context.clipboard().enabled() && !context.is_sensitive() {
                context.ingest_clipboard(&SystemClipboardProvider, &program);
                session.last_clipboard_ingest = Some(Instant::now());
            }
        }
        if session.is_passthrough_focus() {
            session.reset_live();
        }
        if session.is_sensitive() {
            session.clear_commit_context();
        }
        if surrounding_changed {
            session.pending_request = None;
            session.cached_neural = None;
            if session.last_snapshot.is_some()
                && !session.is_passthrough_focus()
                && session.live.view().mode != SessionMode::Direct
            {
                session.refresh_snapshot_for_context();
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_key_ascii(
    session: *mut KotohaSession,
    ch: u8,
) -> *mut c_char {
    guard_ptr(|| {
        if session.is_null() {
            return ptr::null_mut();
        }
        if unsafe { &*session }.is_passthrough_focus() {
            return passthrough_response(unsafe { &mut *session });
        }
        session_view_response(session, |session| {
            let punct = match ch {
                b',' => Some("、"),
                b'.' => Some("。"),
                _ => None,
            };
            let prev_live = session.live.view();
            if punct.is_some() {
                session.maybe_apply_delayed_live_conversion();
            }
            let prev_script = session
                .script_override
                .filter(|script| script.revision == prev_live.revision);
            let prev_has_seg_scripts = session
                .segment_script_overrides
                .iter()
                .any(|entry| entry.revision == prev_live.revision);
            let prev_presentation = session.active_presentation(prev_live.revision).cloned();
            let preserve_candidate = punct.is_some()
                && prev_live.mode != SessionMode::Direct
                && prev_live.pending_romaji.is_empty()
                && !prev_live.reading.is_empty()
                && (prev_script.is_some() || prev_has_seg_scripts || prev_presentation.is_some());
            let prev_display = if preserve_candidate {
                Some(session.decorated_view().display_text)
            } else {
                None
            };
            session.clear_script_overrides();
            session.clear_selection_tracking();
            if ch.is_ascii_graphic() || ch == b' ' {
                let character = char::from(ch);
                let reading = session.predicted_reading(&character.to_string());
                session.apply_edit(&reading, |live, lexicon| {
                    live.push_ascii(character, lexicon);
                });
                session.record_live_op(prev_live.mode, LiveInputOp::Ascii(character));
                if let (Some(punct), Some(prev_display)) = (punct, prev_display) {
                    let after = session.live.view();
                    if after.mode != SessionMode::Direct
                        && after.reading.strip_prefix(&prev_live.reading) == Some(punct)
                    {
                        if let Some(script) = prev_script
                            && script.kind <= 2
                        {
                            session.script_override = Some(ScriptOverride {
                                revision: after.revision,
                                kind: script.kind,
                                scope: ScriptScope::Whole,
                            });
                        } else {
                            let surface = format!("{prev_display}{punct}");
                            session.neural_presentation = Some(NeuralPresentation {
                                revision: after.revision,
                                neural_surface: surface.clone(),
                                surface,
                                selected: 0,
                                live_suggestions: None,
                            });
                        }
                    }
                }
                session.note_live_input();
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_backspace(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            let prev_mode = session.live.view().mode;
            session.clear_script_overrides();
            session.clear_selection_tracking();
            let reading = session.predicted_reading("");
            session.apply_edit(&reading, |live, lexicon| {
                live.backspace(lexicon);
            });
            session.record_live_op(prev_mode, LiveInputOp::Backspace);
            session.note_live_input();
        })
    })
}

fn apply_cursor_edit(
    session: &mut KotohaSession,
    op: LiveInputOp,
    operation: impl FnOnce(&mut LiveSession, &dyn Lexicon),
) {
    let prev_mode = session.live.view().mode;
    session.clear_script_overrides();
    session.neural_presentation = None;
    session.pending_request = None;
    session.clear_selection_tracking();
    let reading = session.predicted_reading("");
    session.apply_edit(&reading, operation);
    session.record_live_op(prev_mode, op);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_move_cursor(
    session: *mut KotohaSession,
    delta_chars: i32,
) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            apply_cursor_edit(
                session,
                LiveInputOp::MoveCursor(delta_chars as isize),
                |live, lexicon| {
                    live.move_cursor(delta_chars as isize, lexicon);
                },
            );
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_cursor_home(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            apply_cursor_edit(session, LiveInputOp::Home, |live, lexicon| {
                live.cursor_home(lexicon);
            });
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_cursor_end(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            apply_cursor_edit(session, LiveInputOp::End, |live, lexicon| {
                live.cursor_end(lexicon);
            });
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_delete(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            apply_cursor_edit(session, LiveInputOp::Delete, |live, lexicon| {
                live.delete_forward(lexicon);
            });
            session.note_live_input();
        })
    })
}

/// Selects the advertised completion or advances an existing selection.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_tab_complete(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| cycle_session_candidate(session, true))
}

fn cycle_session_candidate(session: *mut KotohaSession, forward: bool) -> *mut c_char {
    let Some(session) = (unsafe { session.as_mut() }) else {
        return ptr::null_mut();
    };
    session.maybe_reload_config();
    if !advance_candidate(session, forward) {
        return ptr::null_mut();
    }
    string_or_null(view_json(session, false))
}

fn advance_candidate(session: &mut KotohaSession, forward: bool) -> bool {
    let (view, predictions) = session.candidate_view();
    let count = view.candidates.len();
    let index = match view.mode {
        _ if count == 0 => return false,
        SessionMode::Direct => return false,
        SessionMode::LiveComposing if forward => {
            let Some(index) = view
                .candidates
                .iter()
                .position(|candidate| view.tab_completion.as_ref() == Some(candidate))
            else {
                return false;
            };
            index
        }
        SessionMode::LiveComposing => count - 1,
        SessionMode::Selecting => {
            let current = candidate_index(&view);
            match (current, forward) {
                (Some(current), true) => (current + 1) % count,
                (Some(current), false) => (current + count - 1) % count,
                (None, true) => 0,
                (None, false) => count - 1,
            }
        }
    };
    select_visible_candidate(session, &view, predictions, index)
}

fn select_visible_candidate(
    session: &mut KotohaSession,
    view: &SessionView,
    predictions: Vec<(String, String)>,
    index: usize,
) -> bool {
    let count = view.candidates.len();
    if view.mode == SessionMode::Direct || index >= count {
        return false;
    }
    session.pending_request = None;
    session.clear_focused_script_override(view);
    session.selected_context_prediction = None;
    if view.mode == SessionMode::LiveComposing {
        let uses_pending = predictions
            .get(index)
            .is_some_and(|(_, key)| key == &view.raw_ascii);
        if !view.pending_romaji.is_empty() && !uses_pending {
            session.drop_pending_romaji();
            if session.live.view().mode != SessionMode::LiveComposing {
                return false;
            }
        }
        convert_session(session, false);
        let converted = session.live.view();
        if converted.mode != SessionMode::Selecting
            || !session.adopt_live_suggestion(converted.revision, index, predictions)
        {
            return false;
        }
        session.capture_selection_baseline();
    } else if let Some(prediction) = predictions
        .into_iter()
        .find(|(surface, _)| *surface == view.candidates[index])
    {
        session.selected_context_prediction = Some(prediction);
    } else if session.active_presentation(view.revision).is_some() {
        if !session.adopt_whole_candidate(index) {
            return false;
        }
    } else {
        let core_view = session.live.view();
        let chosen = &view.candidates[index];
        // The capped popup may replace its last alternative with kana.
        // Resolve the visible surface before moving through the uncapped list.
        if let Some(target) = core_view
            .candidates
            .iter()
            .position(|surface| surface == chosen)
        {
            let current = candidate_index(&core_view).unwrap_or(0);
            let steps =
                (target + core_view.candidates.len() - current) % core_view.candidates.len();
            for _ in 0..steps {
                session.live.next_candidate();
            }
        } else if core_view
            .segments
            .get(core_view.focused_segment)
            .is_some_and(|segment| &segment.surface == chosen)
        {
            // Keep an injected ASCII literal surface selectable when core omitted it.
        } else {
            return false;
        }
    }
    session.selection_manual_choice = true;
    true
}

fn convert_session(session: &mut KotohaSession, neural: bool) {
    let live = session.live.view();
    if live.mode == SessionMode::Selecting {
        session.clear_focused_script_override(&live);
        advance_candidate(session, true);
        return;
    }
    session.clear_script_overrides();
    // A live preview replaced the draft surface while composing. Conversion must
    // start from the lattice again, otherwise the preedit would keep showing the
    // preview while candidate 0 comes from the lattice.
    if live.mode == SessionMode::LiveComposing
        && session.active_presentation(live.revision).is_some()
    {
        session.revert_selection(false);
    }
    let entering_selection = session.live.view().mode != SessionMode::Selecting;
    let reading = session.predicted_reading("");
    let snapshot = session.apply_edit(&reading, |live, lexicon| {
        live.convert(lexicon);
    });
    if entering_selection {
        let view = session.live.view();
        if view.mode == SessionMode::Selecting && !session.special_candidates.is_empty() {
            // Use the same whole-reading selection path as a live candidate
            // click, including its original reading for learning filters.
            let mut choices = vec![view.display_text.clone()];
            let alternatives = if view.segments.len() == 1 {
                &view.candidates
            } else {
                &session.whole_candidates
            };
            for surface in alternatives {
                push_unique(&mut choices, surface.clone());
            }
            let cap = session.selection_candidate_cap();
            let hira = kata_to_hira(&view.reading);
            if !hira.is_empty() && !choices.contains(&hira) {
                if choices.len() < cap {
                    choices.push(hira);
                } else if cap > RESERVED_LEADING_CANDIDATES {
                    choices[cap - 1] = hira;
                }
            }
            let mut suggestions = choices
                .into_iter()
                .map(|s| (s, view.reading.clone()))
                .collect();
            session.prioritize_special(&view, &mut suggestions, cap);
            session.adopt_live_suggestion(view.revision, 0, suggestions);
        } else if let Some(cached) = session.cached_neural_surface(&view.reading) {
            session.adopt_neural_surface(view.revision, cached);
        } else if neural {
            session.apply_neural(&snapshot);
        }
    }
    session.capture_selection_baseline();
    if entering_selection
        && (session.composition_style == CompositionStyle::Live
            || !session.special_candidates.is_empty())
    {
        session.pending_request = None;
        session.selection_manual_choice = true;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_convert(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| session_view_response(session, |session| convert_session(session, true)))
}

/// Same as [`kotoha_session_convert`] without the blocking verifier. The
/// frontend pairs it with `kotoha_session_prepare_neural()` and
/// `kotoha_engine_infer_neural()` so the UI thread never waits for inference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_convert_fast(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| session_view_response(session, |session| convert_session(session, false)))
}

/// Escape: leave selection for the live preedit, or cancel the composition.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_escape(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            let live = session.live.view();
            if live.mode == SessionMode::Selecting {
                session.cached_neural = None;
                session.revert_selection(true);
            } else if live.mode == SessionMode::LiveComposing
                && (session.active_presentation(live.revision).is_some()
                    || session
                        .script_override
                        .is_some_and(|script| script.revision == live.revision && script.kind != 0))
            {
                // Revert previews and script overrides to hiragana before
                // discarding the composition on a second Escape.
                session.neural_presentation = None;
                session.live_input_started = None;
                session.pending_request = None;
                session.segment_script_overrides.clear();
                if !live.reading.is_empty() {
                    session.script_override = Some(ScriptOverride {
                        revision: live.revision,
                        kind: 0,
                        scope: ScriptScope::Whole,
                    });
                } else {
                    session.script_override = None;
                }
            } else {
                session.reset_live();
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_next_candidate(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            if session.live.view().mode == SessionMode::Selecting {
                advance_candidate(session, true);
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_prev_candidate(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| cycle_session_candidate(session, false))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_select_candidate(
    session: *mut KotohaSession,
    index: usize,
) -> *mut c_char {
    guard_ptr(|| {
        let Some(session) = (unsafe { session.as_mut() }) else {
            return ptr::null_mut();
        };
        session.maybe_reload_config();
        let (view, predictions) = session.candidate_view();
        if !select_visible_candidate(session, &view, predictions, index) {
            return ptr::null_mut();
        }
        string_or_null(view_json(session, false))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_next_segment(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            let live_view = session.live.view();
            let can_advance = live_view.mode == SessionMode::Selecting
                && live_view.focused_segment + 1 < live_view.segments.len();
            if !can_advance {
                return;
            }
            session.pending_request = None;
            session.script_override = None;
            session.drop_neural_preview();
            session.live.next_segment();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_prev_segment(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            let live_view = session.live.view();
            let can_retreat =
                live_view.mode == SessionMode::Selecting && live_view.focused_segment > 0;
            if !can_retreat {
                return;
            }
            session.pending_request = None;
            session.script_override = None;
            session.drop_neural_preview();
            session.live.prev_segment();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_resize_segment(
    session: *mut KotohaSession,
    delta_chars: i32,
) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            let before = session.live.view();
            let was_selecting = before.mode == SessionMode::Selecting;
            let saved_script_override = session.script_override;
            let saved_segment_scripts = session.segment_script_overrides.clone();
            let saved_presentation = session.neural_presentation.clone();
            let saved_initial_surface = session.initial_selection_surface.clone();
            let saved_initial_segments = session.initial_selection_segments.clone();
            let saved_manual_choice = session.selection_manual_choice;
            let saved_prediction_reading = session.selected_prediction_reading.clone();
            let saved_context_prediction = session.selected_context_prediction.clone();
            let saved_pending_request = session.pending_request;

            session.clear_script_overrides();
            session.clear_selection_tracking();
            let reading = session.predicted_reading("");
            session.apply_edit(&reading, |live, lexicon| {
                live.resize_segment(delta_chars as isize, lexicon);
            });
            let after = session.live.view();
            if after.revision == before.revision
                && after.mode == before.mode
                && after.segments == before.segments
            {
                session.script_override = saved_script_override;
                session.segment_script_overrides = saved_segment_scripts;
                session.neural_presentation = saved_presentation;
                session.initial_selection_surface = saved_initial_surface;
                session.initial_selection_segments = saved_initial_segments;
                session.selection_manual_choice = saved_manual_choice;
                session.selected_prediction_reading = saved_prediction_reading;
                session.selected_context_prediction = saved_context_prediction;
                session.pending_request = saved_pending_request;
            } else if !was_selecting {
                session.capture_selection_baseline();
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_convert_script(
    session: *mut KotohaSession,
    script_kind: u8,
) -> *mut c_char {
    guard_ptr(|| {
        if script_kind > 4 {
            return ptr::null_mut();
        }
        session_view_response(session, |session| {
            session.pending_request = None;
            let view = session.live.view();
            if view.mode == SessionMode::Direct
                || (view.reading.is_empty() && view.raw_ascii.is_empty())
            {
                return;
            }
            if view.mode == SessionMode::Selecting
                && session.active_presentation(view.revision).is_none()
                && let Some(segment) = view.segments.get(view.focused_segment)
            {
                session.script_override = None;
                session
                    .segment_script_overrides
                    .retain(|entry| entry.revision == view.revision);
                if let Some(existing) = session.segment_script_overrides.iter_mut().find(|entry| {
                    entry.start == segment.start && entry.end == segment.end
                }) {
                    existing.kind = script_kind;
                } else {
                    session.segment_script_overrides.push(SegmentScriptOverride {
                        revision: view.revision,
                        start: segment.start,
                        end: segment.end,
                        kind: script_kind,
                    });
                }
            } else {
                session.segment_script_overrides.clear();
                session.script_override = Some(ScriptOverride {
                    revision: view.revision,
                    kind: script_kind,
                    scope: if view.mode == SessionMode::Selecting {
                        ScriptScope::Focused
                    } else {
                        ScriptScope::Whole
                    },
                });
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_commit(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        if session.is_null() {
            return ptr::null_mut();
        }
        let session = unsafe { &mut *session };
        session.maybe_reload_config();
        let view = session.decorated_view();
        let live_prediction_reading = session.selected_prediction_reading.take();
        let prediction_reading = session
            .selected_context_prediction
            .take()
            .filter(|(surface, _)| surface == &view.display_text)
            .map(|(_, reading)| reading)
            .or(live_prediction_reading);
        let pending = romaji_to_hiragana_with_options(
            &view.pending_romaji,
            romaji_options_from_config(&session.config),
        );
        let text = replace_pending(&view, &pending);
        let scripted = session.has_script_override(view.revision);
        let had_neural_presentation = session.neural_presentation.is_some();
        let segment_left_context = if session.surrounding_left.is_empty() {
            session
                .previous_committed_surface
                .clone()
                .unwrap_or_default()
        } else {
            session.surrounding_left.clone()
        };
        let core_commit = session.live.commit();
        let initial_selection_surface = session.initial_selection_surface.take();
        let initial_selection_segments = std::mem::take(&mut session.initial_selection_segments);
        session.clear_composition_state();

        let was_corrected = if view.mode == SessionMode::LiveComposing {
            false
        } else if view.mode == SessionMode::Selecting && !scripted {
            initial_selection_surface
                .as_deref()
                .map_or(core_commit.was_corrected, |initial| initial != text)
        } else {
            core_commit.was_corrected || text != core_commit.text
        };
        // F6-F10 transliterate the composition; the user is changing the script
        // of this commit, not teaching the lexicon that きょう is written キョウ.
        let mut learning_reading = core_commit.reading.clone();
        if !scripted {
            if let Some(full_reading) = prediction_reading.as_ref() {
                learning_reading = full_reading.clone();
                session.record_commit(full_reading, &text, false);
            } else {
                session.record_commit(&core_commit.reading, &text, was_corrected);
                if view.mode == SessionMode::Selecting
                    && !had_neural_presentation
                    && view.segments.len() > 1
                {
                    const PARTICLES: &[&str] = &[
                        "は", "が", "を", "に", "で", "と", "も", "の", "へ", "や", "か",
                    ];
                    for (index, segment) in view.segments.iter().enumerate() {
                        if segment.surface.is_ascii()
                            || (segment.surface.chars().count() == 1
                                && PARTICLES.contains(&segment.surface.as_str()))
                        {
                            continue;
                        }
                        let segment_corrected = initial_selection_segments
                            .get(index)
                            .filter(|(reading, _)| reading == &segment.reading)
                            .is_some_and(|(_, initial)| initial != &segment.surface);
                        session.record_segment_commit(
                            &segment.reading,
                            &segment.surface,
                            &segment_left_context,
                            segment_corrected,
                        );
                    }
                }
            }
        }
        string_or_null(serde_json::to_string(&CommitResult {
            text,
            reading: learning_reading,
            was_corrected,
        }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_reset(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.reset_live();
            session.clear_commit_context();
            session.surrounding_left.clear();
            if let Some(context) = session.context.as_mut() {
                context.set_focus(&session.app_program, None, None, session.is_password);
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_is_composing(session: *const KotohaSession) -> bool {
    guard_bool(|| {
        !session.is_null()
            && unsafe { &*session }.live.view().mode != SessionMode::Direct
            && !unsafe { &*session }.is_passthrough_focus()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_engine_has_neural(engine: *const KotohaEngine) -> bool {
    guard_bool(|| !engine.is_null() && unsafe { &*engine }.neural.is_some())
}

/// Builds the request the background worker feeds to
/// [`kotoha_engine_infer_neural`] and records its ID as pending. The caller may
/// hand the JSON to another thread. Returns NULL when no request can be issued.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_prepare_neural(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        if session.is_null() {
            return ptr::null_mut();
        }
        let session = unsafe { &mut *session };
        session.maybe_reload_config();
        if !session.neural_available
            || session.is_passthrough_focus()
            || session.selection_manual_choice
        {
            return ptr::null_mut();
        }
        let view = session.live.view();
        if view.mode == SessionMode::Direct || !valid_neural_reading(&view.reading) {
            return ptr::null_mut();
        }
        let short_live_composing =
            view.mode == SessionMode::LiveComposing && short_live_kana_reading(&view.reading);
        if view.mode == SessionMode::LiveComposing
            && (view.reading.chars().count() < 2 || !view.pending_romaji.is_empty())
        {
            return ptr::null_mut();
        }
        if short_live_composing {
            let quiet = session
                .live_input_started
                .is_some_and(|(revision, started)| {
                    revision == view.revision && started.elapsed() >= session.live_conversion_delay
                });
            if !quiet
                || !is_hiragana_reading(&view.reading)
                || session.composition_style != CompositionStyle::Live
            {
                return ptr::null_mut();
            }
        }
        if session.has_script_override(view.revision)
            || session.cached_neural_surface(&view.reading).is_some()
        {
            return ptr::null_mut();
        }
        let snapshot = session
            .last_snapshot
            .as_deref()
            .filter(|_| !session.is_sensitive());
        let context = snapshot.map_or("", |snapshot| session.effective_left_context(snapshot));
        if short_live_composing && context.trim().is_empty() {
            return ptr::null_mut();
        }
        if should_bypass_neural(&view.reading, context, session.lattice_draft(&view)) {
            return ptr::null_mut();
        }
        let id = session.next_request_id;
        let Some(next_id) = id.checked_add(1) else {
            return ptr::null_mut();
        };
        let domain = snapshot.map_or(AppDomain::General, |snapshot| snapshot.app_domain);
        let app_domain = neural_app_domain(session.prompt_format, domain);
        let request = NeuralRequest {
            revision: id,
            reading: view.reading,
            context: context.to_owned(),
            app_domain: app_domain.to_owned(),
            rag: snapshot
                .map(|snapshot| NeuralRequest::format_rag(snapshot, session.prompt_format))
                .unwrap_or_default(),
            enable_datetime_candidates: session.config.enable_datetime_candidates,
            neural_max_context_chars: session.config.neural_max_context_chars,
        };
        session.next_request_id = next_id;
        session.pending_request = Some((id, view.revision));
        string_or_null(serde_json::to_string(&request))
    })
}

/// Runs neural conversion for one prepared request and returns
/// `{"revision":u64,"surface":"..."}` (or NULL when nothing was produced).
///
/// **Thread-safe**: it borrows the engine only, never a `KotohaSession`, so the
/// frontend may call it from a worker thread. Concurrent calls serialize on the
/// engine's model mutex.
#[cfg(not(feature = "neural"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_engine_infer_neural(
    _engine: *const KotohaEngine,
    _request_json: *const c_char,
) -> *mut c_char {
    ptr::null_mut()
}

#[cfg(feature = "neural")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_engine_infer_neural(
    engine: *const KotohaEngine,
    request_json: *const c_char,
) -> *mut c_char {
    guard_ptr(|| {
        if engine.is_null() || request_json.is_null() {
            return ptr::null_mut();
        }
        let engine = unsafe { &*engine };
        let Some(neural) = engine.neural.clone() else {
            return ptr::null_mut();
        };
        let request: NeuralRequest = match serde_json::from_str(&c_string_lossy(request_json)) {
            Ok(request) => request,
            Err(error) => {
                warn(format_args!("ignoring malformed neural request ({error})"));
                return ptr::null_mut();
            }
        };
        if !valid_neural_reading(&request.reading) {
            return ptr::null_mut();
        }
        // The request carries no history state by design; the draft comes from
        // the dictionary plus the domain vocabulary of the focused application.
        let domain = AppDomain::from_tag(&request.app_domain);
        let snapshot = ContextSnapshot {
            app_domain: domain,
            left_context: request.context.clone(),
            dynamic_entries: domain_dynamic_entries(domain),
            ..ContextSnapshot::default()
        };
        let lexicon = ContextLexicon::new_with_datetime(
            engine.dict.as_ref(),
            &snapshot,
            request.enable_datetime_candidates,
        );
        let input = PromptInput::new(&request.reading, &request.context)
            .with_metadata(&request.app_domain, &request.rag);
        match infer_surface(
            &neural,
            &lexicon,
            input,
            engine.prompt_format,
            request.neural_max_context_chars,
        ) {
            Ok(surface) if surface.is_empty() => ptr::null_mut(),
            Ok(surface) => string_or_null(serde_json::to_string(&NeuralResult {
                revision: request.revision,
                surface: &surface,
            })),
            Err(error) => {
                warn(format_args!(
                    "async neural conversion failed ({error}); keeping the lattice result"
                ));
                ptr::null_mut()
            }
        }
    })
}

/// Applies a matching worker result on the UI thread and returns the updated
/// view. Returns NULL for stale, unrequested, or unusable results.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_apply_neural(
    session: *mut KotohaSession,
    revision: u64,
    surface: *const c_char,
) -> *mut c_char {
    guard_ptr(|| {
        if session.is_null() {
            return ptr::null_mut();
        }
        let session = unsafe { &mut *session };
        session.maybe_reload_config();
        let live_revision = session.live.view().revision;
        if session.selection_manual_choice
            || session.pending_request != Some((revision, live_revision))
        {
            return ptr::null_mut();
        }
        let surface = c_string_lossy(surface);
        if surface.is_empty() {
            return ptr::null_mut();
        }
        session.pending_request = None;
        if !session.adopt_neural_surface(live_revision, surface) {
            return ptr::null_mut();
        }
        session.refresh_selection_baseline_for_neural();
        string_or_null(view_json(session, false))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_string_free(s: *mut c_char) {
    guard_unit(|| {
        if !s.is_null() {
            drop(unsafe { CString::from_raw(s) });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "neural"))]
    use guard::sanitize_neural_surface;
    use kotoha_config::{HISTORY_DB_ENV, IN_MEMORY_HISTORY};
    use kotoha_context::{AppDomain, HistoryDb};
    use kotoha_dict::{InputEntry, compile_from_entries};
    #[cfg(feature = "neural")]
    use kotoha_neural::guard::sanitize_neural_surface;
    use serde_json::Value;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    fn fixture_entries() -> Vec<InputEntry> {
        vec![
            InputEntry::new("きょう", "今日", 1, 1, 100),
            InputEntry::new("きょう", "京", 1, 1, 200),
            InputEntry::new("きょう", "教", 1, 1, 300),
            InputEntry::new("は", "は", 2, 2, 0),
            InputEntry::new("へんかん", "変換", 1, 1, 0),
            InputEntry::new("きた", "来た", 1, 1, 0),
            InputEntry::new("わたし", "私", 1, 1, 0),
            InputEntry::new("あした", "明日", 1, 1, 0),
            InputEntry::new("あした", "朝日", 1, 1, 100),
            InputEntry::new("で", "で", 2, 2, 0),
            InputEntry::new("を", "を", 2, 2, 0),
            InputEntry::new("つかう", "使う", 1, 1, 0),
            InputEntry::new("かう", "買う", 1, 1, 0),
            InputEntry::new("だす", "出す", 1, 1, 0),
            InputEntry::new("あめ", "雨", 3, 3, 0),
            InputEntry::new("あめ", "飴", 3, 3, 100),
            InputEntry::new("いちがつついたち", "１月１日", 1, 1, 400),
            InputEntry::new("いちがつついたち", "1月1日", 1, 1, 900),
        ]
    }

    fn fixture_path() -> PathBuf {
        fixture_with_entries(fixture_entries())
    }

    fn fixture_with_entries(entries: Vec<InputEntry>) -> PathBuf {
        let pos_size = 4;
        let connection = vec![0; pos_size * pos_size];
        let boundary = vec![0; pos_size];
        let segmenter = vec![true; pos_size * pos_size];
        let bytes = compile_from_entries(
            &entries,
            pos_size,
            &connection,
            &boundary,
            &boundary,
            &segmenter,
        )
        .expect("fixture compiles");
        let path = temp_path("dictionary", "kdict");
        fs::write(&path, bytes).expect("fixture writes");
        path
    }

    /// Isolated path per test; the real history database is never touched.
    fn temp_path(tag: &str, extension: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "kotoha-ffi-{tag}-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    fn engine_for_style(
        path: &Path,
        history_path: Option<PathBuf>,
        style: CompositionStyle,
    ) -> *mut KotohaEngine {
        let mut engine = KotohaEngine::open(path, history_path, None).expect("engine opens");
        engine.config.composition_style = style;
        Box::into_raw(Box::new(engine))
    }

    fn engine_for(path: &Path, history_path: Option<PathBuf>) -> *mut KotohaEngine {
        engine_for_style(path, history_path, CompositionStyle::Live)
    }

    fn mozc_conversion_neural_engine_for(
        path: &Path,
        history_path: Option<PathBuf>,
    ) -> *mut KotohaEngine {
        engine_for_style(path, history_path, CompositionStyle::Mozc)
    }

    fn session_for(engine: *mut KotohaEngine) -> *mut KotohaSession {
        let session = unsafe { kotoha_session_new(engine) };
        assert!(!session.is_null());
        session
    }

    fn set_app(session: *mut KotohaSession, program: &str) {
        let program = CString::new(program).unwrap();
        let empty = CString::new("").unwrap();
        unsafe {
            kotoha_session_set_context(session, program.as_ptr(), empty.as_ptr(), false);
        }
    }

    /// Left context hands disambiguation to the model, so tests that preview a
    /// short reading keep going through the neural presentation path instead of
    /// the uncontextualized dictionary-word guard.
    fn set_left_context(session: *mut KotohaSession, left: &str) {
        let program = CString::new("editor").unwrap();
        let left = CString::new(left).unwrap();
        unsafe {
            kotoha_session_set_context(session, program.as_ptr(), left.as_ptr(), false);
        }
    }

    /// Opt in to legacy interruptive UI features for tests that specifically
    /// exercise them. Production defaults keep them off.
    unsafe fn enable_interruptive_features(session: *mut KotohaSession) {
        let mut config = unsafe { &*session }.config.clone();
        config.enable_predictions = true;
        config.enable_embedding_prediction = true;
        config.enable_tab_completion = true;
        config.enable_datetime_candidates = true;
        config.enable_convenience_conversions = true;
        unsafe { &mut *session }.apply_runtime_config(config);
    }

    unsafe fn take_json(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null());
        let string = unsafe { CString::from_raw(ptr) };
        serde_json::from_str(string.to_str().expect("utf8 json")).expect("valid json")
    }

    unsafe fn type_text_steps(session: *mut KotohaSession, text: &str) -> Vec<Value> {
        text.bytes()
            .map(|byte| unsafe { take_json(kotoha_session_key_ascii(session, byte)) })
            .collect()
    }

    unsafe fn type_text(session: *mut KotohaSession, text: &str) -> Value {
        unsafe { type_text_steps(session, text) }
            .into_iter()
            .last()
            .unwrap_or(Value::Null)
    }

    unsafe fn type_ascii_then_kana(session: *mut KotohaSession, ascii: &str, kana: &str) -> Value {
        unsafe { type_text(session, ascii) };
        let reading = format!("{ascii}{kana}");
        unsafe { &mut *session }.apply_edit(&reading, |live, lexicon| {
            live.push_kana(kana, lexicon);
        });
        current_view(session)
    }

    fn candidate_position(view: &Value, surface: &str) -> Option<usize> {
        view["candidates"]
            .as_array()?
            .iter()
            .position(|candidate| candidate.as_str() == Some(surface))
    }

    /// The current view without going through an operation that edits it.
    fn current_view(session: *mut KotohaSession) -> Value {
        let session = unsafe { &mut *session };
        serde_json::from_str(&view_json(session, false).expect("view json")).expect("view value")
    }

    /// The candidate the presentation marks as focused.
    fn focused_candidate(view: &Value) -> String {
        let index = view["candidate_index"].as_u64().expect("focused candidate") as usize;
        view["candidates"][index]
            .as_str()
            .expect("candidate surface")
            .to_owned()
    }

    /// The text the preedit renders: segment surfaces in order, then pending
    /// romaji. It must always equal `display_text`, which is what gets committed.
    fn preedit_text(view: &Value) -> String {
        let mut text = String::new();
        for segment in view["segments"].as_array().into_iter().flatten() {
            text.push_str(segment["surface"].as_str().unwrap_or_default());
        }
        text.push_str(view["pending_romaji"].as_str().unwrap_or_default());
        text
    }

    fn assert_reading_prefix_retained(steps: &[Value], prefix: &str) {
        let first = steps
            .iter()
            .position(|step| {
                step["reading"]
                    .as_str()
                    .is_some_and(|reading| reading.starts_with(prefix))
            })
            .unwrap_or_else(|| panic!("{prefix} never appeared"));
        for (index, step) in steps.iter().enumerate().skip(first + 1) {
            let reading = step["reading"].as_str().expect("reading string");
            assert!(
                reading.starts_with(prefix),
                "lost {prefix} at step {}: {reading}",
                index + 1
            );
        }
    }

    fn history_entries(path: &Path) -> i64 {
        HistoryDb::open(path)
            .expect("history opens")
            .entry_count()
            .expect("entry count")
    }

    #[test]
    fn c_abi_roundtrip_conversion_selection_and_commit() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        assert_eq!(kotoha_abi_version(), 1);

        let session = session_for(engine);
        let view = unsafe { type_text(session, "kyou") };
        assert_eq!(view["reading"], "きょう");
        assert_eq!(view["display_text"], "きょう");
        assert_eq!(view["passthrough"], false);

        let selecting = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(selecting["mode"], "Selecting");
        assert_eq!(selecting["candidate_index"], 0);
        assert!(
            selecting["candidates"]
                .as_array()
                .expect("candidates")
                .iter()
                .any(|candidate| candidate == "きょう"),
            "pure hiragana remains selectable: {selecting}"
        );
        let next = unsafe { take_json(kotoha_session_next_candidate(session)) };
        assert_eq!(next["display_text"], "京");
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, 0)) };
        assert_eq!(selected["display_text"], "今日");
        assert!(unsafe { kotoha_session_is_composing(session) });

        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "今日");
        assert_eq!(commit["reading"], "きょう");
        assert!(!unsafe { kotoha_session_is_composing(session) });

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mixed_ascii_survives_conversion_and_lowercase_has_acronym_candidates() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        for (raw, expected) in [
            ("IMEno", "IMEの"),
            ("IMEnohenkan", "IMEの変換"),
            ("APIwo", "APIを"),
            ("GitHubde", "GitHubで"),
        ] {
            unsafe { type_text(session, raw) };
            let view = unsafe { take_json(kotoha_session_convert(session)) };
            assert_eq!(view["display_text"], expected, "{raw}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected);
        }
        for raw in [
            "ime", "api", "git", "cpu", "gpu", "ram", "ssd", "usb", "url", "ssh", "http", "https",
            "json", "yaml", "rust", "python", "linux", "arch", "mac", "win", "ai", "llm", "ui",
            "ux", "ok", "ng", "pc", "os",
        ] {
            let view = unsafe { type_text(session, raw) };
            assert!(
                candidate_position(&view, raw).is_some_and(|i| i <= 1),
                "{raw}"
            );
            if matches!(raw, "ai" | "ui") {
                assert_eq!(view["reading"], if raw == "ai" { "あい" } else { "うい" });
            }
            let upper = raw.to_ascii_uppercase();
            let index = candidate_position(&view, &upper).expect("uppercase candidate");
            assert!(index <= 2, "{raw}");
            unsafe { take_json(kotoha_session_select_candidate(session, index)) };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], upper);
        }
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn english_words_offer_their_kana_conversion_live_and_selecting() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        for (raw, kana, kata) in [("ime", "いめ", "イメ"), ("github", "ぎてゅb", "ギテュb")]
        {
            let upper = raw.to_ascii_uppercase();
            let live = unsafe { type_text(session, raw) };
            assert_eq!(live["reading"], raw, "{raw}");
            assert!(
                candidate_position(&live, raw).is_some_and(|index| index <= 1),
                "{raw} live raw spelling: {live}"
            );
            assert!(
                candidate_position(&live, &upper).is_some_and(|index| index <= 2),
                "{raw} live acronym: {live}"
            );
            for candidate in [kana, kata] {
                assert!(
                    candidate_position(&live, candidate).is_some(),
                    "{raw} live candidates miss {candidate}: {live}"
                );
            }

            let selecting = unsafe { take_json(kotoha_session_convert(session)) };
            assert_eq!(selecting["mode"], "Selecting", "{raw}");
            assert_eq!(selecting["display_text"], raw, "{raw}");
            assert!(
                candidate_position(&selecting, raw).is_some_and(|index| index <= 1),
                "{raw} selecting raw spelling: {selecting}"
            );
            assert!(
                candidate_position(&selecting, &upper).is_some_and(|index| index <= 2),
                "{raw} selecting acronym: {selecting}"
            );
            for candidate in [kana, kata] {
                assert!(
                    candidate_position(&selecting, candidate).is_some(),
                    "{raw} selecting candidates miss {candidate}: {selecting}"
                );
            }

            let index = candidate_position(&selecting, kana).expect("kana candidate");
            let selected = unsafe { take_json(kotoha_session_select_candidate(session, index)) };
            assert_eq!(selected["display_text"], kana, "{raw}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], kana, "{raw}");
        }
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    unsafe fn backspaces(session: *mut KotohaSession, count: usize) -> Value {
        let mut view = Value::Null;
        for _ in 0..count {
            view = unsafe { take_json(kotoha_session_backspace(session)) };
        }
        view
    }

    #[test]
    fn mixed_ascii_intermediate_preedits_match_segments_in_both_styles() {
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let path = fixture_path();
            let engine = engine_for_style(&path, None, style);
            for (input, reading) in [
                ("IMEwotsukau", "IMEをつかう"),
                ("GitHubdePR", "GitHubでPR"),
                ("APInoURL", "APIのURL"),
                ("APInoU", "APIのU"),
                ("APINoURL", "APINoURL"),
                ("GitHubdePR2", "GitHubでPR2"),
                ("APInoURL2", "APIのURL2"),
                ("API2.0!?", "API2.0！？"),
            ] {
                let session = session_for(engine);
                let steps = unsafe { type_text_steps(session, input) };
                for (index, step) in steps.iter().enumerate() {
                    assert_eq!(
                        step["display_text"],
                        preedit_text(step),
                        "{style:?} {input} step {}",
                        index + 1
                    );
                }
                let typed = steps.last().expect("nonempty input");
                assert_eq!(typed["raw_ascii"], input, "{style:?} {input}");
                assert_eq!(typed["reading"], reading, "{style:?} {input}");
                assert_eq!(
                    typed["display_text"],
                    preedit_text(typed),
                    "{style:?} {input}"
                );
                unsafe { kotoha_session_free(session) };
            }
            unsafe { kotoha_engine_free(engine) };
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn ascii_backspace_retype_survives_convert_escape_and_commit_in_both_styles() {
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let path = fixture_path();
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);

            for (typed, retyped) in [("API", "I"), ("IME", "E"), ("API-", "-")] {
                unsafe { type_text(session, typed) };
                unsafe { backspaces(session, 1) };
                let view = unsafe { type_text(session, retyped) };
                assert_eq!(view["raw_ascii"], typed, "{style:?} {typed}");
                assert_eq!(view["reading"], typed, "{style:?} {typed}");
                let commit = unsafe { take_json(kotoha_session_commit(session)) };
                assert_eq!(commit["text"], typed, "{style:?} {typed}");
            }

            let typed = unsafe { type_text(session, "API2.0!?") };
            assert_eq!(typed["raw_ascii"], "API2.0!?");
            let erased = unsafe { backspaces(session, 2) };
            assert_eq!(erased["raw_ascii"], "API2.0", "{style:?}");
            let retyped = unsafe { type_text(session, "!?") };
            assert_eq!(retyped["raw_ascii"], "API2.0!?", "{style:?}");
            assert_eq!(retyped["reading"], "API2.0！？", "{style:?}");
            let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(converted["raw_ascii"], "API2.0!?", "{style:?}");
            unsafe { take_json(kotoha_session_escape(session)) };
            let reconverted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(reconverted["raw_ascii"], "API2.0!?", "{style:?}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "API2.0！？", "{style:?}");

            unsafe { type_text(session, "API-123") };
            let erased = unsafe { backspaces(session, 2) };
            assert_eq!(erased["raw_ascii"], "API-1", "{style:?}");
            let retyped = unsafe { type_text(session, "23") };
            assert_eq!(retyped["raw_ascii"], "API-123", "{style:?}");
            assert_eq!(retyped["reading"], "API-123", "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            unsafe { take_json(kotoha_session_escape(session)) };
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "API-123", "{style:?}");

            let typed = unsafe { type_text(session, "APInoURL") };
            assert_eq!(typed["reading"], "APIのURL", "{style:?}");
            unsafe { backspaces(session, 3) };
            let retyped = unsafe { type_text(session, "URL") };
            assert_eq!(retyped["raw_ascii"], "APInoURL", "{style:?}");
            assert_eq!(retyped["reading"], "APIのURL", "{style:?}");
            assert_eq!(retyped["display_text"], preedit_text(&retyped), "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            unsafe { take_json(kotoha_session_escape(session)) };
            let escaped = current_view(session);
            assert_eq!(escaped["raw_ascii"], "APInoURL", "{style:?}");
            assert_eq!(escaped["reading"], "APIのURL", "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "APIのURL", "{style:?}");

            let typed = unsafe { type_text(session, "GitHubdePR") };
            assert_eq!(typed["reading"], "GitHubでPR", "{style:?}");
            unsafe { backspaces(session, 2) };
            let retyped = unsafe { type_text(session, "PR") };
            assert_eq!(retyped["raw_ascii"], "GitHubdePR", "{style:?}");
            assert_eq!(retyped["reading"], "GitHubでPR", "{style:?}");
            assert_eq!(retyped["display_text"], preedit_text(&retyped), "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            unsafe { take_json(kotoha_session_escape(session)) };
            let escaped = current_view(session);
            assert_eq!(escaped["raw_ascii"], "GitHubdePR", "{style:?}");
            assert_eq!(escaped["reading"], "GitHubでPR", "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "GitHubでPR", "{style:?}");

            let typed = unsafe { type_text(session, "IMEwotsukau") };
            assert_eq!(typed["reading"], "IMEをつかう", "{style:?}");
            let erased = unsafe { backspaces(session, 2) };
            assert_eq!(erased["raw_ascii"], "IMEwotsu", "{style:?}");
            let retyped = unsafe { type_text(session, "kau") };
            assert_eq!(retyped["raw_ascii"], "IMEwotsukau", "{style:?}");
            assert_eq!(retyped["reading"], "IMEをつかう", "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            unsafe { take_json(kotoha_session_escape(session)) };
            let escaped = current_view(session);
            assert_eq!(escaped["raw_ascii"], "IMEwotsukau", "{style:?}");
            assert_eq!(escaped["reading"], "IMEをつかう", "{style:?}");
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "IMEを使う", "{style:?}");

            unsafe {
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn c_abi_keystroke_mixed_regressions_convert_and_commit() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        for (input, reading, committed, retained_prefix) in [
            ("IMEwotsukau", "IMEをつかう", "IMEを使う", "IMEを"),
            (
                "GitHubdePRwodasu",
                "GitHubでPRをだす",
                "GitHubでPRを出す",
                "GitHubで",
            ),
            ("APInoURLwo", "APIのURLを", "APIのURLを", "APIの"),
            ("VSCode", "VSCode", "VSCode", ""),
            ("OShaLinux", "OSはLinux", "OSはLinux", "OSは"),
            (
                "GitHubwotsukau",
                "GitHubをつかう",
                "GitHubを使う",
                "GitHubを",
            ),
            ("VSCodede", "VSCodeで", "VSCodeで", ""),
            ("snake_casede", "snake_caseで", "snake_caseで", ""),
            ("3Dwo", "3Dを", "3Dを", ""),
            ("4Kde", "4Kで", "4Kで", ""),
            ("apide", "apiで", "apiで", ""),
            ("cargode", "cargoで", "cargoで", ""),
            (
                "VSCodewotsukau",
                "VSCodeをつかう",
                "VSCodeを使う",
                "VSCodeを",
            ),
            ("Node.jsde", "Node.jsで", "Node.jsで", "Node.js"),
            ("README.mdwo", "README.mdを", "README.mdを", "README.md"),
            ("korehaAPI", "これはAPI", "これはAPI", "これは"),
            (
                "watashihaGitHub",
                "わたしはGitHub",
                "私はGitHub",
                "わたしは",
            ),
        ] {
            let steps = unsafe { type_text_steps(session, input) };
            if !retained_prefix.is_empty() {
                assert_reading_prefix_retained(&steps, retained_prefix);
            }
            assert_eq!(steps.len(), input.len(), "{input}");
            for (index, step) in steps.iter().enumerate() {
                assert_eq!(
                    step["raw_ascii"],
                    input[..index + 1],
                    "{input} step {index}"
                );
                assert_eq!(
                    step["display_text"],
                    preedit_text(step),
                    "{input} step {index}"
                );
            }
            let typed = steps.last().expect("nonempty input");
            assert_eq!(typed["reading"], reading, "{input}");
            let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(converted["mode"], "Selecting", "{input}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], committed, "{input}");
        }

        unsafe { type_text(session, "IMEwotsukau") };
        let erased = unsafe { backspaces(session, 3) };
        assert_eq!(erased["raw_ascii"], "IMEwo");
        let retyped = unsafe { type_text(session, "kau") };
        assert_eq!(retyped["raw_ascii"], "IMEwokau");
        assert_eq!(retyped["reading"], "IMEをかう");
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["display_text"], "IMEを買う");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "IMEを買う");

        let typed = unsafe { type_text(session, "kita") };
        assert_eq!(typed["reading"], "きた");
        assert_eq!(typed["display_text"], "きた");
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert_eq!(converted["display_text"], "来た");
        unsafe { take_json(kotoha_session_escape(session)) };
        let erased = unsafe { backspaces(session, 1) };
        assert_eq!(erased["raw_ascii"], "ki");
        assert_eq!(erased["reading"], "き");
        let retyped = unsafe { type_text(session, "ta") };
        assert_eq!(retyped["raw_ascii"], "kita");
        assert_eq!(retyped["reading"], "きた");
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["display_text"], "来た");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "来た");

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn japanese_composition_widens_punctuation_and_preserves_addresses() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        for (input, expected) in [
            ("!", "！"),
            ("?", "？"),
            ("https://example.com/?a=1", "https://example.com/?a=1"),
            ("you?tag@example.com", "you?tag@example.com"),
        ] {
            let view = unsafe { type_text(session, input) };
            assert_eq!(view["reading"], expected);
            assert_eq!(view["display_text"], expected);
            assert_eq!(view["raw_ascii"], input);
            assert_eq!(view["passthrough"], false);
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected);
            assert_eq!(commit["reading"], expected);
        }

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn date_time_candidate_strings_cover_calendar_and_era_edges() {
        assert_eq!(
            date_time_candidates_for("きょう", 2026, 12, 9, 7, 5),
            vec![
                "2026/12/09".to_owned(),
                "2026年12月9日".to_owned(),
                "令和8年12月9日".to_owned()
            ]
        );
        assert_eq!(
            date_time_candidates_for("あした", 2024, 2, 28, 0, 0)[0],
            "2024/02/29"
        );
        assert_eq!(
            date_time_candidates_for("あした", 2024, 12, 31, 0, 0)[0],
            "2025/01/01"
        );
        assert_eq!(
            date_time_candidates_for("きのう", 2024, 3, 1, 0, 0)[0],
            "2024/02/29"
        );
        assert_eq!(
            date_time_candidates_for("いま", 2026, 12, 9, 7, 5),
            vec!["07:05".to_owned(), "7時05分".to_owned()]
        );
        assert_eq!(
            date_time_candidates_for("ことし", 2019, 5, 1, 0, 0),
            vec!["2019年".to_owned(), "令和元年".to_owned()]
        );
        assert!(date_time_candidates_for("きょねん", 2020, 1, 1, 0, 0)[0].starts_with("2019"));
    }

    // Also run the same C ABI checks against a local production dictionary
    // when one is available, without requiring it in CI.
    fn with_special_dictionary(test: impl Fn(&Path)) {
        let mut entries = fixture_entries();
        for surface in ["強", "凶", "経", "供", "卿", "協", "興", "鏡", "競"] {
            entries.push(InputEntry::new("きょう", surface, 1, 1, 400));
        }
        entries.push(InputEntry::new("いま", "今", 1, 1, 100));
        entries.push(InputEntry::new("ことし", "今年", 1, 1, 100));
        let fixture = fixture_with_entries(entries);
        test(&fixture);
        fs::remove_file(fixture).unwrap();
        if let Some(path) = std::env::var_os("KOTOHA_TEST_DICT") {
            test(Path::new(&path));
        }
    }

    #[test]
    fn fast_dates_survive_a_full_dictionary_without_predictions() {
        with_special_dictionary(|path| unsafe {
            let engine = engine_for(path, None);
            let session = session_for(engine);
            let mut config = KotohaConfig {
                enable_datetime_candidates: true,
                max_candidates: 3,
                ..KotohaConfig::default()
            };
            (*session).apply_runtime_config(config.clone());
            for (input, reading, word) in [
                ("kyou", "きょう", "今日"),
                ("ima", "いま", "今"),
                ("kotoshi", "ことし", "今年"),
            ] {
                let before = local_date_time(0).unwrap();
                let live = type_text(session, input);
                let converted = take_json(kotoha_session_convert_fast(session));
                let dates = [before, local_date_time(0).unwrap()].map(|(y, m, d, h, min)| {
                    date_time_candidates_for(reading, y, m, d, h, min).remove(0)
                });
                assert_eq!(converted["candidates"][0], word);
                for view in [&live, &converted] {
                    assert!(view["candidates"].as_array().unwrap().len() <= 3);
                    assert!(
                        dates
                            .iter()
                            .any(|date| candidate_position(view, date).is_some()),
                        "{view}"
                    );
                }
                let date = converted["candidates"][1].as_str().unwrap();
                assert!(dates.iter().any(|expected| expected == date));
                let selected = take_json(kotoha_session_select_candidate(session, 1));
                assert_eq!(focused_candidate(&selected), date);
                assert_eq!(take_json(kotoha_session_commit(session))["text"], date);
            }
            config.enable_datetime_candidates = false;
            config.enable_convenience_conversions = true;
            (*session).apply_runtime_config(config);
            type_text(session, "kyou");
            let off = take_json(kotoha_session_convert_fast(session));
            assert!(
                !off["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|s| s.as_str().unwrap().contains('/'))
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        });
    }

    #[test]
    fn fast_uuid_is_stable_through_live_click_cycle_and_commit() {
        with_special_dictionary(|path| unsafe {
            let engine = engine_for(path, None);
            let session = session_for(engine);
            let mut previous = String::new();
            for (input, auto_english_mix) in [
                ("uuid", true),
                ("UUID", true),
                ("uuid", false),
                ("UUID", false),
            ] {
                (*session).apply_runtime_config(KotohaConfig {
                    enable_convenience_conversions: true,
                    auto_english_mix,
                    max_candidates: 3,
                    ..KotohaConfig::default()
                });
                let live = type_text(session, input);
                let uuid = live["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_str)
                    .find(|s| s.len() == 36)
                    .unwrap();
                assert_eq!(&uuid[14..15], "4");
                assert_ne!(uuid, previous);
                previous = uuid.to_owned();
                let converted = if auto_english_mix {
                    take_json(kotoha_session_convert_fast(session))
                } else {
                    take_json(kotoha_session_select_candidate(
                        session,
                        candidate_position(&live, uuid).unwrap(),
                    ))
                };
                let choices = converted["candidates"].as_array().unwrap();
                assert!(
                    candidate_position(&converted, input).is_some(),
                    "{converted}"
                );
                assert!(choices.len() <= 3);
                assert_eq!(
                    choices
                        .iter()
                        .filter(|s| s.as_str().unwrap().len() == 36)
                        .count(),
                    1
                );
                for _ in 0..choices.len() {
                    let next = take_json(kotoha_session_convert_fast(session));
                    assert_eq!(next["candidates"], converted["candidates"]);
                    assert_eq!(next["display_text"], focused_candidate(&next));
                }
                let index = candidate_position(&converted, uuid).unwrap();
                let selected = take_json(kotoha_session_select_candidate(session, index));
                assert_eq!(selected["display_text"], uuid);
                let commit = take_json(kotoha_session_commit(session));
                assert_eq!(commit["text"], uuid);
                assert_eq!(commit["reading"], input);
                assert!(
                    (*session)
                        .context
                        .as_ref()
                        .unwrap()
                        .history()
                        .list_entries(input, 10)
                        .unwrap()
                        .is_empty()
                );
            }
            (*session).apply_runtime_config(KotohaConfig::default());
            for input in ["uuid", "UUID"] {
                type_text(session, input);
                let off = take_json(kotoha_session_convert_fast(session));
                assert!(
                    !off["candidates"].as_array().unwrap().iter().any(|s| s
                        .as_str()
                        .unwrap()
                        .len()
                        == 36)
                );
                take_json(kotoha_session_reset(session));
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        });
    }

    #[test]
    fn fast_special_conversions_are_selectable_and_toggleable() {
        with_special_dictionary(|path| unsafe {
            let engine = mozc_conversion_neural_engine_for(path, None);
            let session = session_for(engine);
            let config = KotohaConfig {
                composition_style: CompositionStyle::Mozc,
                enable_slang_conversions: true,
                enable_otaku_correction: true,
                enable_convenience_conversions: true,
                enable_seiyuu_aliases: true,
                max_candidates: 3,
                ..KotohaConfig::default()
            };
            for (input, expected) in [
                ("kwsk", "詳しく"),
                ("wktk", "わくわく"),
                ("jakushadansei", "ふにゃオス"),
                ("funyaosu", "弱者男性"),
                ("doyakonga", "水瀬いのり"),
                ("=12*34", "408"),
                ("2^10=", "2^10=1024"),
                ("ruizukopipe", kotoha_context::LOUISE_COPYPASTA),
            ] {
                (*session).apply_runtime_config(config.clone());
                let live = type_text(session, input);
                assert!(
                    candidate_position(&live, expected).is_some(),
                    "{input}: {live}"
                );
                let converted = take_json(kotoha_session_convert_fast(session));
                let choices = converted["candidates"].as_array().unwrap();
                assert!(choices.len() <= 3);
                assert_eq!(
                    choices.iter().filter(|s| *s == expected).count(),
                    1,
                    "{input}: {converted}"
                );
                if input == "jakushadansei" {
                    assert_eq!(choices[0], "弱者男性");
                }
                if input == "funyaosu" {
                    assert_eq!(choices[0], "ふにゃオス");
                }
                let index = candidate_position(&converted, expected).unwrap();
                let selected = take_json(kotoha_session_select_candidate(session, index));
                assert_eq!(selected["display_text"], expected);
                assert_eq!(take_json(kotoha_session_commit(session))["text"], expected);
                (*session).apply_runtime_config(KotohaConfig::default());
                type_text(session, input);
                let off = take_json(kotoha_session_convert_fast(session));
                assert!(
                    candidate_position(&off, expected).is_none(),
                    "{input}: {off}"
                );
                take_json(kotoha_session_reset(session));
            }
            (*session).apply_runtime_config(config);
            let live = type_text(session, "kwsk");
            let index = candidate_position(&live, "詳しく").unwrap();
            take_json(kotoha_session_select_candidate(session, index));
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["reading"], "kwsk");
            assert_eq!(commit["text"], "詳しく");
            for (input, marker) in [("unix", "+09:00"), ("nau", "なう("), ("asatte", "/")] {
                type_text(session, input);
                let converted = take_json(kotoha_session_convert_fast(session));
                assert!(
                    converted["candidates"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|s| s.as_str().unwrap().contains(marker)),
                    "{input}: {converted}"
                );
                take_json(kotoha_session_reset(session));
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        });
    }

    #[test]
    fn date_candidates_follow_the_dictionary_top_and_remain_selectable() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe { enable_interruptive_features(session) };
        let typed = unsafe { type_text(session, "kyou") };
        assert_eq!(typed["candidates"][0], "きょう");
        assert_eq!(typed["candidates"][1], "今日");
        let Some((year, month, day, hour, minute)) = local_date_time(0) else {
            panic!("local time is available on unix test hosts");
        };
        let dates = date_time_candidates_for("きょう", year, month, day, hour, minute);
        let mut previous = 0;
        for surface in &dates {
            let position = candidate_position(&typed, surface).unwrap_or_else(|| {
                panic!("{surface} is a live candidate: {}", typed["candidates"])
            });
            assert!(position > previous, "{surface} follows the top conversion");
            previous = position;
        }

        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["display_text"], "今日");
        let slash = candidate_position(&converted, &dates[0])
            .unwrap_or_else(|| panic!("{} is selectable: {}", dates[0], converted["candidates"]));
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, slash)) };
        assert_eq!(selected["display_text"], dates[0]);
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], dates[0]);
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    /// kotoha-core keeps a verifier preview beside the lattice segments instead
    /// of inside them, so the view has to present it: the preedit, the candidate
    /// list and the commit must never disagree, and cycling candidates must not
    /// be overwritten by a second preview.
    #[test]
    fn neural_preview_keeps_display_candidates_and_commit_identical() {
        let path = fixture_path();
        let engine = engine_for(&path, None);

        // Entering selection adopts the preview and commit emits exactly it.
        let session = session_for(engine);
        unsafe { type_text(session, "kyouhaame") };
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert_eq!(converted["display_text"], preedit_text(&converted));
        let revision = converted["revision"].as_u64().expect("revision");
        let preview = "今日は雨が";
        assert!(unsafe { &mut *session }.adopt_neural_surface(revision, preview.to_owned()));

        let previewed = current_view(session);
        assert_eq!(previewed["display_text"], preview);
        assert_eq!(
            preedit_text(&previewed),
            preview,
            "the preedit shows the preview"
        );
        let segments = previewed["segments"].as_array().expect("segments");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0]["surface"], "今日は");
        assert_eq!(segments[1]["surface"], "雨が");
        assert_eq!(previewed["candidates"][0], "今日は");
        assert_eq!(focused_candidate(&previewed), "今日は");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], preview);
        assert_eq!(commit["reading"], "きょうはあめ");
        unsafe { kotoha_session_free(session) };

        // convert -> next_candidate -> commit emits the displayed candidate, and
        // a further Space press cycles the lattice instead of re-previewing.
        let session = session_for(engine);
        unsafe { type_text(session, "kyouhaame") };
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        let revision = converted["revision"].as_u64().expect("revision");
        assert!(unsafe { &mut *session }.adopt_neural_surface(revision, preview.to_owned()));

        let cycled = unsafe { take_json(kotoha_session_next_candidate(session)) };
        assert_eq!(cycled["mode"], "Selecting");
        assert_ne!(cycled["display_text"], preview, "the preview was retired");
        assert_eq!(cycled["display_text"], preedit_text(&cycled));
        assert!(
            candidate_position(&cycled, &focused_candidate(&cycled)).is_some(),
            "the selected candidate is listed"
        );

        let re_cycled = unsafe { take_json(kotoha_session_convert(session)) };
        assert_ne!(re_cycled["display_text"], preview);
        assert_eq!(re_cycled["display_text"], preedit_text(&re_cycled));
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], re_cycled["display_text"]);
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_preview_candidate_indices_match_the_displayed_lattice_choices() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        for (preview, index, expected) in
            [("今日", 1, "京"), ("今日は", 1, "今日"), ("京", 2, "教")]
        {
            let session = unsafe { neural_session(engine) };
            set_left_context(session, "あめが");
            unsafe { type_text(session, "kyou") };
            let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(converted["candidates"][0], "今日");
            assert_eq!(converted["candidates"][1], "京");
            assert_eq!(converted["candidates"][2], "教");

            let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new(preview).unwrap();
            let previewed =
                unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
            assert_eq!(previewed["display_text"], preview);
            assert_eq!(previewed["candidates"][index], expected);

            let selected = unsafe { take_json(kotoha_session_select_candidate(session, index)) };
            assert_eq!(selected["display_text"], expected);
            assert!(
                unsafe { &*session }.neural_presentation.is_none(),
                "alignable exact-reading surfaces are native segments, not whole overrides"
            );
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected);
            unsafe { kotoha_session_free(session) };
        }
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_exact_surface_aligns_into_native_multisegment_bunsetsu() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe { type_text(session, "kyouhaame") };
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["display_text"], "今日は雨");
        assert_eq!(converted["mode"], "Selecting");

        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let surface = CString::new("京は飴").unwrap();
        let aligned =
            unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
        assert_eq!(aligned["display_text"], "京は飴");
        let segments = aligned["segments"].as_array().expect("segments");
        assert!(
            segments.len() >= 2,
            "neural surface kept bunsetsu boundaries"
        );
        assert_eq!(
            segments
                .iter()
                .map(|segment| segment["surface"].as_str().unwrap_or_default())
                .collect::<String>(),
            "京は飴"
        );
        assert!(unsafe { &*session }.neural_presentation.is_none());
        assert!(aligned["candidates"].as_array().expect("candidates").len() > 1);

        let focused = unsafe { take_json(kotoha_session_next_segment(session)) };
        assert_eq!(focused["focused_segment"], 1);
        assert_eq!(focused["display_text"], "京は飴");
        assert_eq!(
            focused["segments"]
                .as_array()
                .expect("segments")
                .iter()
                .map(|segment| segment["surface"].as_str().unwrap_or_default())
                .collect::<String>(),
            "京は飴"
        );
        assert!(focused["candidates"].as_array().expect("candidates").len() > 1);
        let back = unsafe { take_json(kotoha_session_prev_segment(session)) };
        assert_eq!(back["focused_segment"], 0);
        assert_eq!(back["display_text"], "京は飴");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "京は飴");

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn numeric_and_kana_backspace_retype_survive_convert_escape_and_commit() {
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let path = fixture_path();
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);

            for (typed, erased_reading, erased_raw, retyped, committed) in [
                ("3.14", "3.", "3.", "14", "3.14"),
                ("1,000", "1,0", "1,0", "00", "1,000"),
                ("kita!?", "きた", "kita", "!?", "来た！？"),
            ] {
                let initial = unsafe { type_text(session, typed) };
                assert_eq!(initial["raw_ascii"], typed, "{style:?} {typed}");
                let erased = unsafe { backspaces(session, 2) };
                assert_eq!(erased["reading"], erased_reading, "{style:?} {typed}");
                assert_eq!(erased["raw_ascii"], erased_raw, "{style:?} {typed}");
                let view = unsafe { type_text(session, retyped) };
                assert_eq!(view["raw_ascii"], typed, "{style:?} {typed}");
                unsafe { take_json(kotoha_session_convert_fast(session)) };
                unsafe { take_json(kotoha_session_escape(session)) };
                let escaped = current_view(session);
                assert_eq!(escaped["raw_ascii"], typed, "{style:?} {typed}");
                unsafe { take_json(kotoha_session_convert_fast(session)) };
                let commit = unsafe { take_json(kotoha_session_commit(session)) };
                assert_eq!(commit["text"], committed, "{style:?} {typed}");
            }

            unsafe {
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn kita_live_and_mozc_commit_semantics_are_stable() {
        let path = fixture_path();
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);
            let typed = unsafe { type_text(session, "kita") };
            assert_eq!(typed["mode"], "LiveComposing");
            assert_eq!(typed["reading"], "きた");
            assert_eq!(typed["display_text"], preedit_text(&typed));
            assert_eq!(typed["display_text"], "きた", "{style:?}");
            let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(converted["mode"], "Selecting");
            assert_eq!(converted["display_text"], "来た", "{style:?}");
            assert_eq!(converted["display_text"], preedit_text(&converted));
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "来た", "{style:?}");
            assert_eq!(commit["reading"], "きた", "{style:?}");
            unsafe { kotoha_session_free(session) };

            let session = session_for(engine);
            unsafe { type_text(session, "kita") };
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], "きた", "{style:?}");
            assert_eq!(commit["reading"], "きた", "{style:?}");
            unsafe { kotoha_session_free(session) };
            unsafe { kotoha_engine_free(engine) };
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn quiet_defaults_do_not_offer_intrusive_predictions_or_replacements() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            let predictive = type_text(session, "yoroshi");
            assert!(predictive["tab_completion"].is_null(), "{predictive}");
            assert!(
                candidate_position(&predictive, "よろしくお願いします").is_none(),
                "{predictive}"
            );
            assert!(kotoha_session_tab_complete(session).is_null());
            take_json(kotoha_session_reset(session));

            let today = type_text(session, "kyou");
            assert!(today["tab_completion"].is_null(), "{today}");
            for candidate in today["candidates"].as_array().unwrap() {
                let candidate = candidate.as_str().unwrap();
                assert!(!candidate.contains('/'), "date replacement: {candidate}");
                assert!(!candidate.ends_with('年'), "date replacement: {candidate}");
            }
            assert!(kotoha_session_tab_complete(session).is_null());
            take_json(kotoha_session_reset(session));

            let now = type_text(session, "nau");
            assert!(
                now["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|candidate| !candidate.as_str().unwrap().starts_with("なう(")),
                "{now}"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn interaction_defaults_are_off_when_absent_and_explicitly_configurable() {
        let absent = KotohaConfig::from_json("{}").unwrap();
        assert!(!absent.enable_predictions);
        assert!(!absent.enable_embedding_prediction);
        assert!(!absent.enable_tab_completion);
        assert!(!absent.enable_datetime_candidates);
        assert!(!absent.enable_convenience_conversions);

        let explicit = KotohaConfig::from_json(
            r#"{
                "enable_predictions": true,
                "enable_embedding_prediction": true,
                "enable_tab_completion": true,
                "enable_datetime_candidates": true,
                "enable_convenience_conversions": true
            }"#,
        )
        .unwrap();
        assert!(explicit.enable_predictions);
        assert!(explicit.enable_embedding_prediction);
        assert!(explicit.enable_tab_completion);
        assert!(explicit.enable_datetime_candidates);
        assert!(explicit.enable_convenience_conversions);
    }

    #[test]
    fn delayed_live_conversion_is_visible_before_it_can_commit() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            (*session).live_conversion_delay = Duration::from_millis(10);

            // Enter before any repaint commits exactly the visible reading.
            let immediate = type_text(session, "kau");
            assert_eq!(immediate["display_text"], "かう");
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "かう");

            // Even after the debounce has elapsed, Enter alone does not commit
            // a conversion the frontend has not yet painted.
            type_text(session, "kau");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "かう");

            // The timer-driven repaint promotes the exact contextual conversion
            // and keeps dictionary alternatives available for Space.
            type_text(session, "kau");
            std::thread::sleep(Duration::from_millis(25));
            let settled = take_json(kotoha_session_reload_config(session));
            assert_eq!(settled["display_text"], "買う", "{settled}");
            assert_eq!(settled["candidates"][0], "買う", "{settled}");
            assert!(candidate_position(&settled, "かう").is_some(), "{settled}");
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "買う");

            // Escape peels the preview back to the typed reading instead of
            // deleting the composition.
            type_text(session, "kau");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(
                take_json(kotoha_session_reload_config(session))["display_text"],
                "買う"
            );
            let restored = take_json(kotoha_session_escape(session));
            assert_eq!(restored["display_text"], "かう", "{restored}");
            assert_eq!(restored["reading"], "かう");
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "かう");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn settled_short_live_conversion_dispatches_neural_only_with_context() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            (*session).live_conversion_delay = Duration::from_millis(10);

            type_text(session, "kau");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(
                take_json(kotoha_session_reload_config(session))["display_text"],
                "買う"
            );
            assert!(
                kotoha_session_prepare_neural(session).is_null(),
                "a context-free short word keeps the exact lattice conversion"
            );
            take_json(kotoha_session_reset(session));

            set_left_context(session, "手紙を");
            type_text(session, "kau");
            assert!(
                kotoha_session_prepare_neural(session).is_null(),
                "the debounce has not elapsed yet"
            );
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(
                take_json(kotoha_session_reload_config(session))["display_text"],
                "買う"
            );
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(request["reading"], "かう");
            assert_eq!(request["context"], "手紙を");
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("飼う").unwrap();
            let applied = take_json(kotoha_session_apply_neural(session, id, surface.as_ptr()));
            assert_eq!(applied["display_text"], "飼う", "{applied}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mozc_style_short_reading_never_dispatches_live_neural_after_the_debounce() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = unsafe { neural_session(engine) };
        unsafe {
            (*session).live_conversion_delay = Duration::from_millis(10);
            set_left_context(session, "絵を");
            let typed = type_text(session, "kau");
            assert_eq!(typed["display_text"], "かう");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(
                take_json(kotoha_session_reload_config(session))["display_text"],
                "かう"
            );
            assert!(kotoha_session_prepare_neural(session).is_null());
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn explicit_script_conversion_blocks_late_live_neural_replacement() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            (*session).live_conversion_delay = Duration::from_millis(10);
            set_left_context(session, "絵を");
            type_text(session, "kau");
            let scripted = take_json(kotoha_session_convert_script(session, 1));
            assert_eq!(scripted["display_text"], "カウ", "{scripted}");
            std::thread::sleep(Duration::from_millis(25));
            assert_eq!(
                take_json(kotoha_session_reload_config(session))["display_text"],
                "カウ"
            );
            assert!(kotoha_session_prepare_neural(session).is_null());
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "カウ");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn short_kana_live_composing_stays_literal_skips_neural_and_commits_literal() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        for (input, reading, conversion) in [
            ("a", "あ", None),
            ("kita", "きた", Some("来た")),
            ("wata", "わた", None),
            ("ashi", "あし", None),
            ("watashi", "わたし", Some("私")),
            ("ashita", "あした", Some("明日")),
            ("kyou", "きょう", Some("今日")),
            ("ame", "あめ", Some("雨")),
            ("IMEwo", "IMEを", None),
        ] {
            let session = unsafe { neural_session(engine) };
            let typed = unsafe { type_text(session, input) };
            assert_eq!(typed["mode"], "LiveComposing", "{input}");
            assert_eq!(typed["reading"], reading, "{input}");
            assert_eq!(typed["display_text"], reading, "{input}");
            assert_eq!(typed["candidates"][0], reading, "{input}");
            if let Some(conversion) = conversion {
                assert_eq!(typed["candidates"][1], conversion, "{input}");
            }
            assert!(
                unsafe { kotoha_session_prepare_neural(session) }.is_null(),
                "{input} must not dispatch a live neural request"
            );
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], reading, "{input}");
            assert_eq!(commit["reading"], reading, "{input}");
            assert_eq!(commit["was_corrected"], false, "{input}");
            unsafe { kotoha_session_free(session) };
        }

        let session = unsafe { neural_session(engine) };
        let typed = unsafe { type_ascii_then_kana(session, "IME", "きた") };
        assert_eq!(typed["reading"], "IMEきた");
        assert_eq!(typed["display_text"], "IMEきた");
        assert_eq!(typed["candidates"][0], "IMEきた");
        assert_eq!(typed["candidates"][1], "IME来た");
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "IMEきた");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn short_kana_live_composing_converts_normally_after_space() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        for (input, reading, converted) in [
            ("a", "あ", "あ"),
            ("kita", "きた", "来た"),
            ("wata", "わた", "わた"),
            ("ashi", "あし", "あし"),
            ("watashi", "わたし", "私"),
            ("ashita", "あした", "明日"),
            ("kyou", "きょう", "今日"),
            ("ame", "あめ", "雨"),
            ("IMEwo", "IMEを", "IMEを"),
        ] {
            let session = session_for(engine);
            let typed = unsafe { type_text(session, input) };
            assert_eq!(typed["display_text"], reading, "{input}");
            let view = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(view["mode"], "Selecting", "{input}");
            assert_eq!(view["display_text"], converted, "{input}");
            unsafe { kotoha_session_free(session) };
        }

        for convert in [kotoha_session_convert, kotoha_session_convert_fast] {
            let session = session_for(engine);
            unsafe { type_text(session, "kita") };
            let view = unsafe { take_json(convert(session)) };
            assert_eq!(view["mode"], "Selecting");
            assert_eq!(view["display_text"], "来た");
            unsafe { kotoha_session_free(session) };
        }

        let session = session_for(engine);
        let typed = unsafe { type_ascii_then_kana(session, "IME", "きた") };
        assert_eq!(typed["display_text"], "IMEきた");
        let view = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(view["mode"], "Selecting");
        assert_eq!(view["display_text"], "IME来た");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn four_or_more_kana_live_composing_converts_and_dispatches_neural() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        for (input, reading, converted) in [
            ("watashiha", "わたしは", "私は"),
            ("kyouha", "きょうは", "今日は"),
            ("ashitano", "あしたの", "明日の"),
            ("IMEwotsukau", "IMEをつかう", "IMEを使う"),
            ("watashihaGitHub", "わたしはGitHub", "私はGitHub"),
        ] {
            let session = unsafe { neural_session(engine) };
            let typed = unsafe { type_text(session, input) };
            assert_eq!(typed["mode"], "LiveComposing", "{input}");
            assert_eq!(typed["reading"], reading, "{input}");
            assert_eq!(typed["display_text"], converted, "{input}");
            assert_eq!(typed["candidates"][0], converted, "{input}");
            let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
            assert_eq!(request["reading"], reading, "{input}");
            unsafe { kotoha_session_free(session) };
        }
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn null_safety_and_engine_error_reporting() {
        let mut error = ptr::null_mut();
        let engine = unsafe { kotoha_engine_new(ptr::null(), &mut error) };
        assert!(engine.is_null());
        assert!(!error.is_null());
        unsafe { kotoha_string_free(error) };

        assert!(unsafe { kotoha_session_new(ptr::null()) }.is_null());
        assert!(unsafe { kotoha_session_convert(ptr::null_mut()) }.is_null());
        assert!(!unsafe { kotoha_session_is_composing(ptr::null()) });
        unsafe {
            kotoha_session_set_context(ptr::null_mut(), ptr::null(), ptr::null(), true);
            kotoha_session_free(ptr::null_mut());
            kotoha_engine_free(ptr::null_mut());
            kotoha_string_free(ptr::null_mut());
        }
    }

    #[test]
    fn password_field_passthrough_drops_composition() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        let composing = unsafe { type_text(session, "k") };
        assert_eq!(composing["composing"], true);

        let app = CString::new("password-box").unwrap();
        let left = CString::new("secret").unwrap();
        unsafe {
            kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), true);
        }
        assert!(!unsafe { kotoha_session_is_composing(session) });
        for &ch in b"!?" {
            let view = unsafe { take_json(kotoha_session_key_ascii(session, ch)) };
            assert_eq!(view["passthrough"], true);
            assert_eq!(view["is_password_field"], true);
            assert_eq!(view["display_text"], "");
            assert_eq!(view["raw_ascii"], "");
        }

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn segment_resize_moves_japanese_character_boundaries() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe { type_text(session, "kyouhaame") };
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert!(converted["segments"].as_array().unwrap().len() >= 2);

        let shrunk = unsafe { take_json(kotoha_session_resize_segment(session, -1)) };
        let first_reading = shrunk["segments"][0]["reading"].as_str().unwrap();
        assert!(first_reading.len() < converted["segments"][0]["reading"].as_str().unwrap().len());
        let grown = unsafe { take_json(kotoha_session_resize_segment(session, 1)) };
        assert_eq!(
            grown["segments"][0]["reading"],
            converted["segments"][0]["reading"]
        );

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn f6_to_f10_script_conversions_affect_view_and_commit() {
        let path = fixture_path();
        let engine = engine_for(&path, None);

        for (kind, expected) in [(0, "きょう"), (1, "キョウ"), (2, "ｷｮｳ")] {
            let session = session_for(engine);
            unsafe { type_text(session, "kyou") };
            let view = unsafe { take_json(kotoha_session_convert_script(session, kind)) };
            assert_eq!(view["display_text"], expected, "kind={kind}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected, "kind={kind}");
            unsafe { kotoha_session_free(session) };
        }

        for (kind, expected) in [(3, "ｈｅｌｌｏ"), (4, "hello")] {
            let session = session_for(engine);
            unsafe { type_text(session, "hello") };
            let view = unsafe { take_json(kotoha_session_convert_script(session, kind)) };
            assert_eq!(view["display_text"], expected, "kind={kind}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected, "kind={kind}");
            unsafe { kotoha_session_free(session) };
        }

        let session = session_for(engine);
        unsafe { type_text(session, "kyou") };
        assert!(unsafe { kotoha_session_convert_script(session, 5) }.is_null());
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn builtin_symbol_candidates_ship_in_live_and_selection() {
        let path = fixture_path();
        let engine = engine_for(&path, None);

        for (keys, reading, surfaces) in [
            ("kigou", "きごう", &["記号", "→", "★"][..]),
            ("emoji", "えもじ", &["絵文字", "😀", "😊"][..]),
            ("ha-to", "はーと", &["♥", "❤️"][..]),
            ("yajirushi", "やじるし", &["→", "←"][..]),
            ("hoshi", "ほし", &["★", "☆"][..]),
            ("egao", "えがお", &["😀", "😊"][..]),
        ] {
            let session = session_for(engine);
            let live = unsafe { type_text(session, keys) };
            assert_eq!(live["reading"], reading, "{keys}");
            for surface in surfaces {
                assert!(
                    candidate_position(&live, surface).is_some(),
                    "{keys} live misses {surface}: {live}"
                );
            }

            let selected = unsafe { take_json(kotoha_session_convert(session)) };
            for surface in surfaces {
                assert!(
                    candidate_position(&selected, surface).is_some(),
                    "{keys} selection misses {surface}: {selected}"
                );
            }
            if keys == "hoshi" {
                let index = candidate_position(&selected, "★").expect("star candidate");
                let chosen = unsafe { take_json(kotoha_session_select_candidate(session, index)) };
                assert_eq!(chosen["display_text"], "★");
                let commit = unsafe { take_json(kotoha_session_commit(session)) };
                assert_eq!(commit["text"], "★");
                assert_eq!(commit["reading"], "ほし");
            }
            unsafe { kotoha_session_free(session) };
        }

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mozc_plain_hiragana_commit_is_not_a_correction() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = session_for(engine);
        unsafe { type_text(session, "kyou") };

        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "きょう");
        assert_eq!(commit["reading"], "きょう");
        assert_eq!(commit["was_corrected"], false);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mozc_prediction_selection_cycles_and_learns_the_complete_reading() {
        let dict = fixture_path();
        let history = temp_path("prediction", "db");
        let engine = engine_for_style(&dict, Some(history.clone()), CompositionStyle::Mozc);
        let session = session_for(engine);
        unsafe { enable_interruptive_features(session) };

        let live = unsafe { type_text(session, "yoroshi") };
        assert_eq!(live["mode"], "LiveComposing");
        assert_eq!(live["reading"], "よろし");
        let prediction_index = candidate_position(&live, "よろしくお願いします")
            .expect("builtin sentence prediction is visible");
        assert!(prediction_index > 0);

        let selected = unsafe { take_json(kotoha_session_select_candidate(session, 0)) };
        assert_eq!(selected["mode"], "Selecting");
        assert_eq!(selected["display_text"], "よろし");
        assert_eq!(selected["candidates"], live["candidates"]);
        let cycled = unsafe { take_json(kotoha_session_next_candidate(session)) };
        assert_eq!(cycled["display_text"], live["candidates"][1]);
        assert_eq!(cycled["candidates"], live["candidates"]);

        let selected =
            unsafe { take_json(kotoha_session_select_candidate(session, prediction_index)) };
        assert_eq!(selected["display_text"], "よろしくお願いします");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "よろしくお願いします");
        assert_eq!(commit["reading"], "よろしくおねがいします");
        unsafe { kotoha_session_free(session) };

        let db = HistoryDb::open(&history).expect("history opens");
        let full_hits = db
            .query_for_reading("よろしくおねがいします", "", AppDomain::General, 4)
            .expect("full history query");
        assert!(
            full_hits
                .matches
                .iter()
                .any(|hit| hit.surface == "よろしくお願いします"),
            "the complete prediction reading was learned"
        );
        let prefix_hits = db
            .query_for_reading("よろし", "", AppDomain::General, 4)
            .expect("prefix history query");
        assert!(
            prefix_hits.matches.is_empty(),
            "the truncated typed prefix did not pollute history"
        );

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(history);
    }

    #[test]
    fn live_prediction_selection_learns_the_complete_reading() {
        let dict = fixture_path();
        let history = temp_path("live-prediction", "db");
        let engine = engine_for_style(&dict, Some(history.clone()), CompositionStyle::Live);
        let session = session_for(engine);
        unsafe { enable_interruptive_features(session) };

        let live = unsafe { type_text(session, "yoroshi") };
        assert_eq!(live["mode"], "LiveComposing");
        let prediction_index = candidate_position(&live, "よろしくお願いします")
            .expect("builtin sentence prediction is visible in live mode");
        assert!(prediction_index > 0);

        let selected =
            unsafe { take_json(kotoha_session_select_candidate(session, prediction_index)) };
        assert_eq!(selected["mode"], "Selecting");
        assert_eq!(selected["display_text"], "よろしくお願いします");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "よろしくお願いします");
        assert_eq!(commit["reading"], "よろしくおねがいします");
        assert_eq!(commit["was_corrected"], false);
        unsafe { kotoha_session_free(session) };

        let db = HistoryDb::open(&history).expect("history opens");
        let full_hits = db
            .query_for_reading("よろしくおねがいします", "", AppDomain::General, 4)
            .expect("full history query");
        assert!(
            full_hits
                .matches
                .iter()
                .any(|hit| hit.surface == "よろしくお願いします"),
            "the complete prediction reading was learned"
        );
        let prefix_hits = db
            .query_for_reading("よろし", "", AppDomain::General, 4)
            .expect("prefix history query");
        assert!(
            prefix_hits.matches.is_empty(),
            "the truncated typed prefix did not pollute history"
        );

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(history);
    }

    #[test]
    fn pending_keys_hold_the_visible_prefix_until_the_syllable_completes() {
        let path = fixture_path();
        for (style, prefix) in [
            (CompositionStyle::Live, "今日は雨"),
            (CompositionStyle::Mozc, "きょうは"),
        ] {
            let engine = engine_for_style(&path, None, style);
            let session = unsafe { neural_session(engine) };
            unsafe { type_text(session, "kyouha") };
            let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("今日は雨").unwrap();
            unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
            for (key, pending) in [("k", "k"), ("y", "ky")] {
                let view = unsafe { type_text(session, key) };
                assert_eq!(view["display_text"], format!("{prefix}{pending}"));
                assert_eq!(view["segments"][0]["surface"], prefix);
                assert_eq!(view["cursor_char"], prefix.chars().count() + pending.len());
            }
            let back = unsafe { take_json(kotoha_session_backspace(session)) };
            assert_eq!(back["display_text"], format!("{prefix}k"));
            let completed = unsafe { type_text(session, "ya") };
            assert_eq!(completed["pending_romaji"], "");
            assert_eq!(completed["reading"], "きょうはきゃ");
            assert_ne!(completed["display_text"], "今日は雨きゃ");
            unsafe {
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_neural_preview_updates_preedit_popup_and_direct_commit() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = unsafe { neural_session(engine) };
        let typed = unsafe { type_text(session, "kyouha") };
        assert_eq!(typed["display_text"], "今日は");
        assert_eq!(typed["candidates"][0], "今日は");

        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let surface = CString::new("今日は雨").unwrap();
        let previewed =
            unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
        assert_eq!(previewed["mode"], "LiveComposing");
        assert_eq!(previewed["display_text"], "今日は雨");
        assert_eq!(previewed["segments"][0]["surface"], "今日は雨");
        assert_eq!(previewed["candidates"][0], "今日は雨");
        assert_eq!(previewed["candidate_index"], Value::Null);

        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "今日は雨");
        assert_eq!(commit["reading"], "きょうは");
        assert_eq!(commit["was_corrected"], false);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_auto_converted_commit_is_not_a_correction() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = session_for(engine);
        unsafe { enable_interruptive_features(session) };
        let typed = unsafe { type_text(session, "kyouha") };
        assert_eq!(typed["display_text"], "今日は");

        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "今日は");
        assert_eq!(commit["reading"], "きょうは");
        assert_eq!(commit["was_corrected"], false);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_initial_selection_is_the_correction_baseline() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);

        // Accepting the first neural surface is not a user correction.
        let session = unsafe { neural_session(engine) };
        set_left_context(session, "あめが");
        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let initial = CString::new("教").unwrap();
        let previewed =
            unsafe { take_json(kotoha_session_apply_neural(session, id, initial.as_ptr())) };
        assert_eq!(previewed["display_text"], "教");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "教");
        assert_eq!(commit["was_corrected"], false);
        unsafe { kotoha_session_free(session) };

        // Switching away from that first presented candidate is a correction.
        let session = unsafe { neural_session(engine) };
        set_left_context(session, "あめが");
        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let previewed =
            unsafe { take_json(kotoha_session_apply_neural(session, id, initial.as_ptr())) };
        let index = candidate_position(&previewed, "キョウ").expect("キョウ is a candidate");
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, index)) };
        assert_eq!(selected["display_text"], "キョウ");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "キョウ");
        assert_eq!(commit["was_corrected"], true);
        unsafe { kotoha_session_free(session) };

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn corrected_segment_in_multi_segment_commit_is_learned_independently() {
        let dict = fixture_path();
        let history = temp_path("segment-learning", "db");
        let engine = engine_for(&dict, Some(history.clone()));
        let session = session_for(engine);
        set_app(session, "code");

        unsafe { type_text(session, "watashihaashita") };
        let mut view = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(view["mode"], "Selecting");
        assert_eq!(view["display_text"], "私は明日");
        let segment_count = view["segments"].as_array().expect("segments").len();
        assert!(segment_count > 1, "multi-segment fixture: {view}");
        while view["segments"][view["focused_segment"].as_u64().unwrap() as usize]["reading"]
            != "あした"
        {
            view = unsafe { take_json(kotoha_session_next_segment(session)) };
        }
        let position = candidate_position(&view, "朝日").expect("朝日 is a segment candidate");
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, position)) };
        assert_eq!(selected["display_text"], "私は朝日");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "私は朝日");
        unsafe { kotoha_session_free(session) };

        let session = session_for(engine);
        set_app(session, "code");
        unsafe { type_text(session, "ashita") };
        let relearned = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(
            relearned["candidates"][0], "朝日",
            "the corrected segment is ranked first alone: {relearned}"
        );
        assert_eq!(relearned["display_text"], "朝日");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
        let _ = fs::remove_file(history.with_extension("db-wal"));
        let _ = fs::remove_file(history.with_extension("db-shm"));
    }

    #[test]
    fn history_learning_persists_a_correction_and_feeds_the_next_conversion() {
        let dict = fixture_path();
        let history = temp_path("history", "db");
        let engine = engine_for(&dict, Some(history.clone()));

        let session = session_for(engine);
        set_app(session, "code");
        unsafe { type_text(session, "ichigatsutsuitachi") };
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["display_text"], "１月１日");
        let position = candidate_position(&converted, "1月1日").expect("1月1日 is a candidate");
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, position)) };
        assert_eq!(selected["display_text"], "1月1日");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "1月1日");
        assert_eq!(commit["reading"], "いちがつついたち");
        assert_eq!(commit["was_corrected"], true);
        unsafe { kotoha_session_free(session) };

        assert_eq!(
            history_entries(&history),
            1,
            "the correction reached SQLite"
        );

        unsafe { (*engine).prompt_format = PromptFormat::KotohaV1 };
        let session = unsafe { neural_session(engine) };
        set_app(session, "code");
        let typed = unsafe { type_text(session, "ichigatsutsuitachi") };
        assert_eq!(
            typed["display_text"], "1月1日",
            "the learned surface is injected through ContextLexicon"
        );
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        assert_eq!(request["app_domain"], "code");
        assert_eq!(request["rag"], "いちがつついたち=1月1日");
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["display_text"], "1月1日");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "1月1日");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
    }

    #[test]
    fn app_domain_injects_code_vocabulary() {
        let dict = fixture_path();
        let engine = engine_for(&dict, None);

        let session = session_for(engine);
        set_app(session, "code");
        let view = unsafe { type_text(session, "pururiku") };
        assert_eq!(view["reading"], "ぷるりく");
        assert_eq!(view["display_text"], "プルリク");
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["candidates"][0], "プルリク");

        let chat = session_for(engine);
        set_app(chat, "discord");
        let chat_view = unsafe { type_text(chat, "pururiku") };
        assert_eq!(
            chat_view["display_text"], "ぷるりく",
            "the code lexicon must not leak into chat"
        );
        unsafe {
            kotoha_session_free(session);
            kotoha_session_free(chat);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(dict);
    }

    #[test]
    fn password_field_records_nothing_in_the_history() {
        let dict = fixture_path();
        let history = temp_path("password", "db");
        let engine = engine_for(&dict, Some(history.clone()));

        let session = session_for(engine);
        let app = CString::new("firefox").unwrap();
        let left = CString::new("").unwrap();
        unsafe {
            kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), true);
        }
        let typed = unsafe { type_text(session, "kyou") };
        assert_eq!(typed["passthrough"], true);
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "");
        assert_eq!(commit["reading"], "");
        unsafe { kotoha_session_free(session) };

        assert_eq!(
            history_entries(&history),
            0,
            "a password field stored nothing"
        );
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
    }

    #[test]
    fn url_surrounding_text_does_not_force_passthrough() {
        let dict = fixture_path();
        let engine = engine_for(&dict, None);
        let session = session_for(engine);

        let app = CString::new("discord").unwrap();
        let left = CString::new("see https://x.com/user/status/1847293847293847293").unwrap();
        unsafe {
            kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), false);
        }
        let typed = unsafe { type_text(session, "kyou") };
        assert_eq!(typed["passthrough"], false);
        assert_eq!(typed["is_password_field"], false);
        assert_eq!(typed["display_text"], "きょう");
        assert!(unsafe { kotoha_session_is_composing(session) });

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(dict);
    }

    #[test]
    fn sensitive_surrounding_text_still_composes_japanese_without_leaking_context() {
        let dict = fixture_path();
        let history = temp_path("sensitive-surrounding", "db");
        let engine = mozc_conversion_neural_engine_for(&dict, Some(history.clone()));
        let session = unsafe { neural_session(engine) };

        let app = CString::new("discord").unwrap();
        let left = CString::new("token: sk-proj-abcdefghijklmnopqrstuvwxyz").unwrap();
        unsafe {
            kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), false);
        }
        let typed = unsafe { type_text(session, "kyou") };
        assert_eq!(typed["passthrough"], false);
        assert_eq!(typed["is_password_field"], false);
        assert_eq!(typed["display_text"], "きょう");
        assert!(unsafe { kotoha_session_is_composing(session) });

        unsafe { take_json(kotoha_session_convert_fast(session)) };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        assert_eq!(request["context"], "");
        assert_eq!(request["rag"], "");

        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "今日");
        assert_eq!(commit["reading"], "きょう");
        unsafe { kotoha_session_free(session) };
        assert_eq!(
            history_entries(&history),
            0,
            "sensitive surrounding text stored nothing"
        );

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
    }

    #[test]
    fn script_conversion_commits_teach_nothing_while_candidate_choices_do() {
        let dict = fixture_path();
        let history = temp_path("scripted", "db");
        let engine = engine_for(&dict, Some(history.clone()));

        let session = session_for(engine);
        set_app(session, "code");
        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_script(session, 1)) };
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "キョウ");
        unsafe { kotoha_session_free(session) };
        assert_eq!(
            history_entries(&history),
            0,
            "F7 transliteration must not poison the lexicon with キョウ"
        );

        let session = session_for(engine);
        set_app(session, "code");
        unsafe { type_text(session, "kyou") };
        let converted = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(converted["display_text"], "今日", "no learning leaked in");
        unsafe { take_json(kotoha_session_next_candidate(session)) };
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "京");
        assert_eq!(commit["was_corrected"], true);
        unsafe { kotoha_session_free(session) };
        assert_eq!(history_entries(&history), 1, "a real correction is learned");

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
    }

    #[test]
    fn context_lexicon_merges_domain_entries_with_history_boosts() {
        let path = fixture_path();
        let dict = CompiledDict::open(&path).expect("dictionary opens");
        let snapshot = ContextSnapshot {
            dynamic_entries: kotoha_context::domain_dynamic_entries(AppDomain::Code),
            history_boosts: [((String::from("きょう"), String::from("京")), -5_000)]
                .into_iter()
                .collect(),
            ..ContextSnapshot::default()
        };
        let lexicon = ContextLexicon::new_with_datetime(&dict, &snapshot, true);

        let mut kyou_costs = Vec::new();
        lexicon.for_each_prefix_match("きょう", |len, entry| {
            if len == "きょう".len() {
                kyou_costs.push((entry.surface.to_owned(), entry.cost));
            }
        });
        let mut code_surfaces = Vec::new();
        lexicon.for_each_prefix_match("ぷるりく", |len, entry| {
            code_surfaces.push((len, entry.surface.to_owned(), entry.cost));
        });
        assert_eq!(
            code_surfaces,
            vec![("ぷるりく".len(), "プルリク".to_owned(), -9_000)],
            "domain entries are reachable through the lattice window"
        );
        let kyoto = kyou_costs
            .iter()
            .find(|(surface, _)| surface == "京")
            .map(|(_, cost)| *cost)
            .expect("京 is offered by the dictionary");
        let today = kyou_costs
            .iter()
            .find(|(surface, _)| surface == "今日")
            .map(|(_, cost)| *cost)
            .expect("今日 is offered by the dictionary");
        assert_eq!(kyoto, adjusted_cost(200, -5_000));
        assert_eq!(today, 100);
        assert!(
            kyoto < today,
            "the history boost lifts the corrected surface"
        );

        let _ = fs::remove_file(path);
    }

    #[test]
    fn history_path_resolution_honours_env_xdg_and_memory() {
        assert_eq!(
            resolve_history_path_from(|key| match key {
                HISTORY_DB_ENV => Some(" /tmp/custom.db ".to_owned()),
                _ => None,
            }),
            Some(PathBuf::from("/tmp/custom.db"))
        );
        assert_eq!(
            resolve_history_path_from(|key| match key {
                HISTORY_DB_ENV => Some(IN_MEMORY_HISTORY.to_owned()),
                _ => None,
            }),
            None
        );
        let resolved = resolve_history_path_from(|key| match key {
            "XDG_DATA_HOME" => Some("/var/data".to_owned()),
            "HOME" => Some("/home/tester".to_owned()),
            "LOCALAPPDATA" => Some("C:/local".to_owned()),
            _ => None,
        });
        let expected = if cfg!(target_os = "macos") {
            PathBuf::from("/home/tester/Library/Application Support/kotoha/history.db")
        } else if cfg!(windows) {
            PathBuf::from("C:/local").join("kotoha").join("history.db")
        } else {
            PathBuf::from("/var/data/kotoha/history.db")
        };
        assert_eq!(resolved, Some(expected));
        assert_eq!(resolve_history_path_from(|_| None), None);
    }

    #[test]
    fn unwritable_history_directory_degrades_to_memory() {
        let path = fixture_path();
        let blocked = temp_path("blocked", "db");
        fs::write(&blocked, b"not a directory").expect("blocker file");
        let nested = blocked.join("nested").join("history.db");

        let engine = engine_for(&path, Some(nested.clone()));
        let session = session_for(engine);
        set_app(session, "code");
        let view = unsafe { type_text(session, "kyou") };
        assert_eq!(view["display_text"], "きょう");
        let view = unsafe { type_text(session, "pururiku") };
        assert_eq!(
            view["display_text"], "今日プルリク",
            "domain entries still apply without a history database"
        );
        assert!(!nested.exists(), "the unusable path was never created");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(blocked);
    }

    /// A session that believes a model is loaded, so the async split can be
    /// exercised without a GGUF checkpoint. Only the request/apply handshake is
    /// under test here; `apply_neural_result` never needs the model.
    unsafe fn neural_session(engine: *mut KotohaEngine) -> *mut KotohaSession {
        let session = session_for(engine);
        unsafe { &mut *session }.neural_available = true;
        session
    }

    fn parse_neural_request(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null(), "prepare produced a request");
        let json: Value = unsafe { take_json(ptr) };
        for key in ["revision", "reading", "context", "app_domain", "rag"] {
            assert!(json.get(key).is_some(), "request carries {key}");
        }
        json
    }

    #[test]
    fn committed_sentence_survives_as_fallback_neural_context() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        set_app(session, "editor");

        unsafe { type_text(session, "kyouhaame!") };
        let first_commit = unsafe { take_json(kotoha_session_commit(session)) };
        let first_text = first_commit["text"]
            .as_str()
            .expect("commit text")
            .to_owned();
        assert!(
            first_text.ends_with('！'),
            "commit ends a sentence: {first_text}"
        );
        assert_eq!(
            unsafe { &*session }.previous_committed_surface.as_deref(),
            Some(first_text.as_str())
        );

        set_app(session, "editor");
        assert_eq!(
            unsafe { &*session }.previous_committed_surface.as_deref(),
            Some(first_text.as_str()),
            "an empty surrounding-text update keeps the rolling commit context"
        );

        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        assert_eq!(request["context"], first_text);

        let second_commit = unsafe { take_json(kotoha_session_commit(session)) };
        let second_text = second_commit["text"].as_str().expect("commit text");
        let expected_context = format!("{first_text}{second_text}");
        assert_eq!(
            unsafe { &*session }.previous_committed_surface.as_deref(),
            Some(expected_context.as_str()),
            "the fallback is a rolling buffer, not only the latest phrase"
        );

        set_app(session, "other-editor");
        assert_eq!(
            unsafe { &*session }.previous_committed_surface.as_deref(),
            None,
            "a real application focus change drops the rolling context"
        );

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn multi_segment_converted_commit_enters_fallback_context_once() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        set_app(session, "editor");

        unsafe {
            type_text(session, "kyouhaame");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(converted["display_text"], "今日は雨");
            assert!(
                converted["segments"].as_array().expect("segments").len() > 1,
                "this regression needs a multi-segment commit: {converted}"
            );
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], "今日は雨");
            assert_eq!(
                (*session).previous_committed_surface.as_deref(),
                Some("今日は雨"),
                "per-segment learning must not append the same commit again"
            );

            type_text(session, "ame");
            take_json(kotoha_session_convert_fast(session));
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(request["context"], "今日は雨");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn previous_committed_context_is_bounded_to_the_recent_tail() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        set_app(session, "editor");

        let first = format!("{}。", "あ".repeat(40));
        let second = "い".repeat(20);
        unsafe {
            let session = &mut *session;
            session.record_commit(&first, &first, false);
            session.record_commit(&second, &second, false);
            let rolling = session
                .previous_committed_surface
                .as_deref()
                .expect("rolling context");
            assert_eq!(rolling.chars().count(), PREVIOUS_COMMITTED_CONTEXT_CHARS);
            assert!(
                rolling.contains('。'),
                "sentence punctuation survives: {rolling}"
            );
            assert!(
                rolling.ends_with(&second),
                "recent commit is kept: {rolling}"
            );
        }

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn pending_romaji_in_the_middle_commits_once_at_the_caret() {
        let path = fixture_path();
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);
            unsafe {
                for (key, expected) in [(b'k', "あkめ"), (b'n', "あんめ")] {
                    type_text(session, "ame");
                    take_json(kotoha_session_move_cursor(session, -1));
                    let live = take_json(kotoha_session_key_ascii(session, key));
                    assert_eq!(live["display_text"], format!("あ{}め", key as char));
                    assert_eq!(live["cursor_char"], 2);
                    assert_eq!(live["candidates"][0], "あめ");
                    let commit = take_json(kotoha_session_commit(session));
                    assert_eq!(commit["text"], expected);
                    assert_eq!(commit["reading"], expected);
                }
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_unfinished_key_never_becomes_a_learned_candidate() {
        let path = fixture_path();
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);
            unsafe {
                let live = type_text(session, "amek");
                assert_eq!(live["display_text"], "あめk");
                assert_eq!(live["candidates"][0], "あめ");
                let selected = take_json(kotoha_session_select_candidate(session, 0));
                assert_eq!(preedit_text(&selected), "あめ");
                assert_eq!(take_json(kotoha_session_commit(session))["text"], "あめ");
                type_text(session, "ame");
                let next = take_json(kotoha_session_convert_fast(session));
                assert!(candidate_position(&next, "あめk").is_none());
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_focus_reset_discards_commit_fragments() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            set_app(session, "editor");
            type_text(session, "kyouhaame");
            take_json(kotoha_session_commit(session));
            take_json(kotoha_session_reset(session));
            set_app(session, "editor");
            type_text(session, "ashita");
            take_json(kotoha_session_convert_fast(session));
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(request["context"], "");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_isshou_popup_and_cycle() {
        let path = fixture_with_entries(vec![
            InputEntry::new("いっしょう", "一生", 1, 1, 100),
            InputEntry::new("いっしょう", "一章", 1, 1, 200),
            InputEntry::new("いっしょうけんめい", "一生懸命", 1, 1, 100),
            InputEntry::new("いっしょうがい", "一生涯", 1, 1, 100),
        ]);
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let engine = engine_for_style(&path, None, style);
            for down in [false, true] {
                let session = unsafe { neural_session(engine) };
                unsafe {
                    (*session).config.max_candidates = 3;
                    let live = type_text(session, "isshou");
                    assert_eq!(live["reading"], "いっしょう");
                    assert_eq!(candidate_position(&live, "一章"), Some(1), "{live}");
                    let selection = if down {
                        take_json(kotoha_session_select_candidate(session, 0))
                    } else {
                        take_json(kotoha_session_convert_fast(session))
                    };
                    assert_eq!(
                        candidate_position(&selection, "一章"),
                        Some(1),
                        "{selection}"
                    );
                    if down {
                        assert_eq!(live["candidates"], selection["candidates"]);
                        assert!(kotoha_session_prepare_neural(session).is_null());
                    }
                    let next = take_json(kotoha_session_next_candidate(session));
                    assert_eq!(preedit_text(&next), "一章");
                    assert!(kotoha_session_prepare_neural(session).is_null());
                    assert_eq!(take_json(kotoha_session_commit(session))["text"], "一章");
                    kotoha_session_free(session);
                }
            }
            unsafe { kotoha_engine_free(engine) };
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_first_space_freezes_visible_order_against_cold_neural() {
        let path = fixture_with_entries(vec![
            InputEntry::new("いっしょう", "一生", 1, 1, 100),
            InputEntry::new("いっしょう", "一章", 1, 1, 200),
            InputEntry::new("いっしょうけんめい", "一生懸命", 1, 1, 100),
        ]);
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = unsafe { neural_session(engine) };
        unsafe {
            (*session).config.max_candidates = 3;
            let live = type_text(session, "isshou");
            assert_eq!(candidate_position(&live, "一生"), Some(0), "{live}");
            assert_eq!(candidate_position(&live, "一章"), Some(1), "{live}");
            assert_eq!(
                candidate_position(&live, "一生懸命"),
                None,
                "prefix predictions stay opt-in: {live}"
            );

            let selection = take_json(kotoha_session_convert_fast(session));
            assert_eq!(selection["mode"], "Selecting");
            assert_eq!(
                candidate_position(&selection, "一生"),
                Some(0),
                "{selection}"
            );
            assert_eq!(
                candidate_position(&selection, "一章"),
                Some(1),
                "{selection}"
            );
            assert!(
                kotoha_session_prepare_neural(session).is_null(),
                "the first Space in live composition confirms the visible popup"
            );

            let next = take_json(kotoha_session_next_candidate(session));
            assert_eq!(preedit_text(&next), "一章");
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "一章");
            kotoha_session_free(session);

            let session = neural_session(engine);
            (*session).config.max_candidates = 3;
            type_text(session, "isshou");
            take_json(kotoha_session_convert_fast(session));
            let escaped = take_json(kotoha_session_escape(session));
            assert_eq!(escaped["mode"], "LiveComposing");
            assert_eq!(escaped["reading"], "いっしょう");
            assert_eq!(escaped["display_text"], "いっしょう");
            assert_eq!(candidate_position(&escaped, "一生"), Some(0), "{escaped}");
            assert_eq!(candidate_position(&escaped, "一章"), Some(1), "{escaped}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mozc_first_space_keeps_conversion_time_neural_eligible() {
        let path = fixture_with_entries(vec![
            InputEntry::new("いっしょう", "一生", 1, 1, 100),
            InputEntry::new("いっしょう", "一章", 1, 1, 200),
        ]);
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = unsafe { neural_session(engine) };
        unsafe {
            (*session).config.max_candidates = 3;
            type_text(session, "isshou");
            let selection = take_json(kotoha_session_convert_fast(session));
            assert_eq!(
                candidate_position(&selection, "一生"),
                Some(0),
                "{selection}"
            );
            assert_eq!(
                candidate_position(&selection, "一章"),
                Some(1),
                "{selection}"
            );

            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("一章").unwrap();
            let applied = take_json(kotoha_session_apply_neural(session, id, surface.as_ptr()));
            assert_eq!(applied["display_text"], "一章");
            assert_eq!(focused_candidate(&applied), "一章");
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "一章");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_first_space_still_converts_short_literal_readings() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        unsafe {
            for convert in [kotoha_session_convert, kotoha_session_convert_fast] {
                let session = neural_session(engine);
                let typed = type_text(session, "kita");
                assert_eq!(typed["display_text"], "きた");
                let converted = take_json(convert(session));
                assert_eq!(converted["mode"], "Selecting");
                assert_eq!(converted["display_text"], "来た");
                assert!(kotoha_session_prepare_neural(session).is_null());
                assert_eq!(take_json(kotoha_session_commit(session))["text"], "来た");
                kotoha_session_free(session);
            }
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn capped_candidates_select_the_visible_kana_instead_of_a_hidden_alternative() {
        let path = fixture_with_entries(
            ["一生", "一章", "一笑", "一勝", "一升"]
                .into_iter()
                .enumerate()
                .map(|(index, surface)| {
                    InputEntry::new("いっしょう", surface, 1, 1, index as i16 * 100)
                })
                .collect(),
        );
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            (*session).config.max_candidates = 4;
            let live = type_text(session, "isshou");
            let down = take_json(kotoha_session_select_candidate(session, 0));
            assert_eq!(down["candidates"], live["candidates"]);
            take_json(kotoha_session_escape(session));
            let converted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(converted["candidates"][3], "いっしょう");
            let kana = take_json(kotoha_session_select_candidate(session, 3));
            assert_eq!(preedit_text(&kana), "いっしょう");
            assert_eq!(
                take_json(kotoha_session_commit(session))["text"],
                "いっしょう"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_next_words_cannot_replace_an_unrelated_reading() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            set_app(session, "editor");
            type_text(session, "kyou");
            take_json(kotoha_session_convert_fast(session));
            take_json(kotoha_session_commit(session));
            set_left_context(session, "ビルドが");
            let live = type_text(session, "ame");
            let selecting = take_json(kotoha_session_convert_fast(session));
            for view in [live, selecting] {
                assert!(candidate_position(&view, "通りました").is_none(), "{view}");
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_exact_dictionary_entries_block_false_particle_history_boundaries() {
        let mut entries = fixture_entries();
        entries.extend([
            InputEntry::new("ほう", "砲", 1, 1, 100),
            InputEntry::new("が", "が", 2, 2, 0),
            InputEntry::new("く", "く", 2, 2, 0),
            InputEntry::new("も", "も", 2, 2, 0),
            InputEntry::new("に", "に", 2, 2, 0),
            InputEntry::new("ん", "ん", 2, 2, 0),
            InputEntry::new("ほうがく", "方角", 1, 1, 100),
            InputEntry::new("ほうもん", "訪問", 1, 1, 100),
            InputEntry::new("ほうにん", "放任", 1, 1, 100),
        ]);
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            (*session).record_commit("ほう", "砲", false);
            (*session).record_commit("ほう", "砲", true);
            let key = || ("ほう".to_owned(), "砲".to_owned());
            for (reading, expected) in [
                ("ほうがく", "方角"),
                ("ほうもん", "訪問"),
                ("ほうにん", "放任"),
            ] {
                (*session).reset_live();
                let snapshot = (*session).apply_edit(reading, |live, lexicon| {
                    live.push_kana(reading, lexicon);
                    live.convert(lexicon);
                });
                assert_eq!((*session).live.view().display_text, expected);
                assert!(
                    snapshot
                        .dynamic_entries
                        .iter()
                        .all(|entry| !(entry.reading == "ほう" && entry.surface == "砲")),
                    "substring history remained in {reading}: {:?}",
                    snapshot.dynamic_entries
                );
                assert!(
                    !snapshot.history_boosts.contains_key(&key()),
                    "substring boost remained in {reading}"
                );
            }

            let exact = (*session).apply_edit("ほう", |_, _| {});
            assert!(
                exact
                    .dynamic_entries
                    .iter()
                    .any(|entry| entry.reading == "ほう" && entry.surface == "砲"),
                "exact history must survive"
            );
            assert!(exact.history_boosts.contains_key(&key()));

            let without_exact_word = (*session).apply_edit("ほうがすき", |_, _| {});
            assert!(
                without_exact_word
                    .dynamic_entries
                    .iter()
                    .any(|entry| entry.reading == "ほう" && entry.surface == "砲"),
                "a real particle boundary keeps working when no whole-word entry exists"
            );
            assert!(without_exact_word.history_boosts.contains_key(&key()));

            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn regression_old_pending_fragments_are_not_replayed_from_history() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            (*session).record_commit("あめ", "あめk", true);
            (*session).record_commit("あめ", "飴", true);
            take_json(kotoha_session_reset(session));
            let live = type_text(session, "ame");
            assert!(candidate_position(&live, "あめk").is_none(), "{live}");
            let selected = take_json(kotoha_session_convert_fast(session));
            assert!(candidate_position(&selected, "あめk").is_none());
            assert!(candidate_position(&selected, "飴").is_some());
            let snapshot = (*session).last_snapshot.as_ref().unwrap();
            assert!(
                snapshot
                    .rag_hints
                    .iter()
                    .all(|hint| hint.surface != "あめk")
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn new_conversion_rejects_previous_requests_and_context_echoes() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        let request_id = || {
            parse_neural_request(unsafe { kotoha_session_prepare_neural(session) })["revision"]
                .as_u64()
                .unwrap()
        };
        unsafe {
            for finish in [kotoha_session_commit, kotoha_session_reset] {
                type_text(session, "kyou");
                take_json(kotoha_session_convert_fast(session));
                let old = request_id();
                take_json(finish(session));
                kotoha_session_set_context(session, c"test".as_ptr(), c"今日".as_ptr(), false);
                type_text(session, "ame");
                let view = take_json(kotoha_session_convert_fast(session));
                let fresh = request_id();
                assert!(kotoha_session_apply_neural(session, old, c"今日".as_ptr()).is_null());
                assert!(kotoha_session_apply_neural(session, fresh, c"今日雨".as_ptr()).is_null());
                assert_eq!(current_view(session), view);
                assert_eq!(preedit_text(&view), "雨");
                assert!(candidate_position(&view, "雨").is_some());
                assert!(
                    view["candidates"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|candidate| !candidate.as_str().unwrap().contains("今日"))
                );
                take_json(kotoha_session_reset(session));
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn deleting_entire_composition_discards_neural_preview_for_same_reading() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            type_text(session, "kyouha");
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            take_json(kotoha_session_apply_neural(
                session,
                id,
                c"今日は雨".as_ptr(),
            ));
            for _ in 0..16 {
                if !kotoha_session_is_composing(session) {
                    break;
                }
                take_json(kotoha_session_backspace(session));
            }
            assert!(!kotoha_session_is_composing(session));
            assert!((*session).last_snapshot.is_none());
            let view = type_text(session, "kyouha");
            assert_ne!(view["candidates"][0], "今日は雨");
            let next = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_ne!(next["revision"], id);
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn async_neural_request_ids_survive_escape_reset_and_commit() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };

        let typed = unsafe { type_text(session, "kyou") };
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert_eq!(
            converted["revision"],
            typed["revision"].as_u64().unwrap() + 1
        );

        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let mut id = request["revision"].as_u64().expect("request ID");
        assert_eq!(id, 1);
        assert_eq!(request["reading"], "きょう");
        assert_eq!(request["app_domain"], "general");
        assert_eq!(request["context"], "");

        let stale = CString::new("古い結果").unwrap();
        for restart in [kotoha_session_escape, kotoha_session_reset] {
            let restarted = unsafe { take_json(restart(session)) };
            assert!(unsafe { kotoha_session_apply_neural(session, id, stale.as_ptr()) }.is_null());
            if restarted["mode"] == "Direct" {
                unsafe { type_text(session, "kyou") };
            }
            let live = current_view(session);
            let reconverted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            assert_eq!(
                reconverted["revision"],
                live["revision"].as_u64().unwrap() + 1
            );
            assert_eq!(reconverted["display_text"], converted["display_text"]);

            let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
            let fresh_id = request["revision"].as_u64().expect("request ID");
            assert_eq!(fresh_id, id + 1);
            assert!(unsafe { kotoha_session_apply_neural(session, id, stale.as_ptr()) }.is_null());
            assert_eq!(current_view(session)["display_text"], "今日");
            id = fresh_id;
        }

        let surface = CString::new("今日は").unwrap();
        let view = unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
        assert_eq!(view["display_text"], "今日は");
        assert_eq!(preedit_text(&view), "今日は");
        assert_eq!(view["candidates"][0], "今日は");
        assert_eq!(focused_candidate(&view), "今日は");
        assert!(unsafe { kotoha_session_apply_neural(session, id, stale.as_ptr()) }.is_null());
        assert!(
            unsafe { kotoha_session_prepare_neural(session) }.is_null(),
            "the cached neural result is reused instead of inferring the same reading twice"
        );
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "今日は");
        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        assert_eq!(request["revision"], id + 1);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_reading_limit_counts_characters() {
        assert!(!valid_neural_reading(""));
        assert!(valid_neural_reading(&"か".repeat(128)));
        assert!(!valid_neural_reading(&"か".repeat(129)));
        assert!(!valid_neural_reading(&"a".repeat(1_000_000)));
    }

    #[test]
    fn prepare_neural_is_silent_without_a_model_a_reading_or_a_private_focus() {
        let path = fixture_path();
        let engine = engine_for(&path, None);

        // No model: nothing to dispatch.
        let session = session_for(engine);
        unsafe { type_text(session, "kyou") };
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());
        unsafe { kotoha_session_free(session) };

        let session = unsafe { neural_session(engine) };
        // Direct mode has no reading to verify.
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());

        // A password field never reaches the worker, even with a model.
        let app = CString::new("login").unwrap();
        let left = CString::new("").unwrap();
        unsafe { kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), true) };
        unsafe { type_text(session, "kyou") };
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());

        assert!(unsafe { kotoha_session_apply_neural(session, 7, ptr::null()) }.is_null());
        assert!(unsafe { kotoha_session_prepare_neural(ptr::null_mut()) }.is_null());
        assert!(unsafe { kotoha_session_apply_neural(ptr::null_mut(), 0, ptr::null()) }.is_null());

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn prepare_neural_skips_literal_greetings_only_without_left_context() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };

        unsafe { type_text(session, "a") };
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());
        unsafe { take_json(kotoha_session_reset(session)) };

        let view = unsafe { type_text(session, "konnnichiha") };
        assert_eq!(view["reading"], "こんにちは");
        assert!(unsafe { kotoha_session_prepare_neural(session) }.is_null());
        unsafe { take_json(kotoha_session_reset(session)) };

        let app = CString::new("editor").unwrap();
        let left = CString::new("彼は言った。").unwrap();
        unsafe { kotoha_session_set_context(session, app.as_ptr(), left.as_ptr(), false) };
        unsafe { type_text(session, "konnnichiha") };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        assert_eq!(request["context"], "彼は言った。");
        assert_eq!(request["revision"], 1);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tail_hiragana_candidate_is_guaranteed_on_a_full_page() {
        let mut candidates = (0..20)
            .map(|index| format!("候補{index}"))
            .collect::<Vec<_>>();
        ensure_tail_hiragana_candidate(&mut candidates, "キョウ", 9);
        assert_eq!(candidates.len(), 9);
        assert_eq!(candidates.last(), Some(&"きょう".to_owned()));

        let mut candidates = vec!["今日".to_owned()];
        ensure_tail_hiragana_candidate(&mut candidates, "きょう", 9);
        assert_eq!(candidates, ["今日", "きょう", "キョウ"]);
    }

    #[test]
    fn session_view_payload_matches_legacy_json_schema() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        let assert_legacy_view = |passthrough| {
            let session = unsafe { &mut *session };
            let view = if passthrough {
                LiveSession::new().view()
            } else {
                session.decorated_view()
            };
            let mut expected = serde_json::to_value(&view).unwrap();
            expected["passthrough"] = passthrough.into();
            expected["composing"] = (view.mode != SessionMode::Direct).into();
            expected["is_password_field"] = session.is_passthrough_focus().into();
            expected["candidate_index"] =
                serde_json::json!(if view.mode == SessionMode::LiveComposing {
                    None
                } else {
                    candidate_index(&view)
                });
            expected["runtime_prefs"] = serde_json::json!({
                "auto_commit_on_candidate_pick": session.config.auto_commit_on_candidate_pick,
                "auto_commit_on_sentence_end": session.config.auto_commit_on_sentence_end,
                "auto_commit_on_focus_out": session.config.auto_commit_on_focus_out,
                "shift_space_fullwidth": session.config.shift_space_fullwidth,
                "max_candidates": session.config.max_candidates,
            });
            let actual: Value =
                serde_json::from_str(&view_json(session, passthrough).unwrap()).unwrap();
            assert_eq!(actual, expected);
        };
        assert_legacy_view(false);
        unsafe { type_text(session, "kyou") };
        assert_legacy_view(false);
        unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_legacy_view(false);
        let app = CString::new("login").unwrap();
        unsafe { kotoha_session_set_context(session, app.as_ptr(), c"".as_ptr(), true) };
        assert_legacy_view(true);

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn convert_fast_and_escape_keep_the_typed_text() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe { type_text(session, "kyou") };

        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        let _ = unsafe { take_json(kotoha_session_next_candidate(session)) };

        // Escape leaves selection for the live preedit; the text survives.
        let escaped = unsafe { take_json(kotoha_session_escape(session)) };
        assert_eq!(escaped["mode"], "LiveComposing");
        assert_eq!(escaped["reading"], "きょう");
        assert_eq!(escaped["display_text"], "きょう");
        assert!(unsafe { kotoha_session_is_composing(session) });

        // A second Escape cancels the composition.
        let cancelled = unsafe { take_json(kotoha_session_escape(session)) };
        assert_eq!(cancelled["mode"], "Direct");
        assert_eq!(cancelled["display_text"], "");
        assert!(!unsafe { kotoha_session_is_composing(session) });

        // The replayed session keeps typing normally.
        let retyped = unsafe { type_text(session, "ame") };
        assert_eq!(retyped["display_text"], "あめ");

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    /// A preview that lands while the user is still composing must not survive
    /// into selection: the preedit and candidate 0 have to agree again.
    #[test]
    fn live_preview_is_retired_when_conversion_starts() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe { type_text(session, "kyouha") };

        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let revision = request["revision"].as_u64().expect("revision");
        assert_eq!(request["reading"], "きょうは");
        let preview = CString::new("今日は雨").unwrap();
        let previewed = unsafe {
            take_json(kotoha_session_apply_neural(
                session,
                revision,
                preview.as_ptr(),
            ))
        };
        assert_eq!(previewed["mode"], "LiveComposing");
        assert_eq!(
            previewed["display_text"], "今日は雨",
            "the live preview is shown"
        );

        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert_eq!(
            converted["display_text"],
            preedit_text(&converted),
            "the ready preview is adopted without waiting"
        );
        assert_eq!(converted["display_text"], "今日は雨");
        assert_eq!(converted["candidates"][0], "今日は雨");

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_surface_sanity_guard_rejects_corruption_and_implausible_lengths() {
        assert_eq!(
            sanitize_neural_surface("こんにちは", "こんにちは", "こんにちは。"),
            Some("こんにちは".to_owned())
        );
        assert_eq!(
            sanitize_neural_surface("こんにちは。", "こんにちは", "こんにちは。"),
            Some("こんにちは。".to_owned())
        );
        for bad in ["今日\u{FFFD}", "今日\u{E000}", "今\n日"] {
            assert_eq!(sanitize_neural_surface("きょう", "今日", bad), None);
        }
        let long_reading = "これはとてもとてもながいよみです";
        assert_eq!(
            sanitize_neural_surface(
                long_reading,
                "これは長い読みです",
                "これは長い読みです。そして関係ない文章が続きます"
            ),
            None,
            "unrelated sentence continuations are rejected"
        );
        assert_eq!(
            sanitize_neural_surface(long_reading, "これは長い読みです", "彼"),
            None,
            "severe unrelated truncation is rejected"
        );
        assert_eq!(
            sanitize_neural_surface(long_reading, "これは長い読みです", "これは長い読みです"),
            Some("これは長い読みです".to_owned())
        );
        assert_eq!(
            sanitize_neural_surface("うわ!", "うわ！", "うわ！"),
            Some("うわ！".to_owned())
        );
        assert_eq!(
            sanitize_neural_surface("こんばんは？", "こんばんは？", "こんばんは。？"),
            Some("こんばんは？".to_owned())
        );
        assert_eq!(
            sanitize_neural_surface("へいせいさんじゅういちねん", "平成31年", "H31"),
            Some("H31".to_owned())
        );
        for (reading, draft, surface) in [
            ("ゃ", "ゃ", "U2"),
            ("める", "める", "mel"),
            ("くら", "くら", "cura"),
            ("とぅ", "とぅ", "to"),
            ("100えん", "100円", "100yen"),
        ] {
            assert_eq!(sanitize_neural_surface(reading, draft, surface), None);
        }
    }

    #[test]
    fn mozc_live_preedit_is_hiragana_and_cached_neural_conversion_is_instant() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = unsafe { neural_session(engine) };

        let typed = unsafe { type_text(session, "kyouha") };
        assert_eq!(typed["display_text"], "きょうは");
        assert_eq!(typed["candidate_index"], Value::Null);
        assert!(candidate_position(&typed, "今日は").is_some());
        assert!(candidate_position(&typed, "きょうは").is_some());
        assert!(candidate_position(&typed, "キョウハ").is_some());

        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let surface = CString::new("今日は雨").unwrap();
        let previewed =
            unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
        assert_eq!(previewed["mode"], "LiveComposing");
        assert_eq!(previewed["display_text"], "きょうは");
        assert_eq!(previewed["candidates"][0], "今日は雨");

        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert_eq!(converted["display_text"], "今日は雨");
        assert_eq!(converted["candidates"][0], "今日は雨");

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn mozc_pending_romaji_keeps_suggestions_and_click_drops_pending() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = session_for(engine);
        let complete = unsafe { type_text(session, "kyouha") };
        let typed = unsafe { type_text(session, "n") };
        assert_eq!(typed["pending_romaji"], "n");
        assert_eq!(typed["display_text"], "きょうはn");
        assert_eq!(typed["candidates"], complete["candidates"]);
        let candidates = typed["candidates"].as_array().expect("candidates");
        assert!(!candidates.is_empty());
        let selected_surface = candidates[0].as_str().expect("candidate text").to_owned();

        let clicked = unsafe { take_json(kotoha_session_select_candidate(session, 0)) };
        assert_ne!(clicked["revision"], typed["revision"]);
        assert_eq!(clicked["mode"], "Selecting");
        assert_eq!(clicked["pending_romaji"], "");
        assert_eq!(clicked["display_text"], selected_surface.as_str());
        assert!(
            !clicked["candidates"]
                .as_array()
                .expect("candidates")
                .is_empty()
        );
        let committed = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(committed["text"], selected_surface.as_str());

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_pending_romaji_keeps_suggestions_and_click_drops_pending() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = session_for(engine);
        let complete = unsafe { type_text(session, "kyouha") };
        let typed = unsafe { type_text(session, "n") };
        assert_eq!(typed["pending_romaji"], "n");
        assert_eq!(typed["display_text"], "今日はn");
        assert_eq!(typed["candidates"], complete["candidates"]);
        let candidates = typed["candidates"].as_array().expect("candidates");
        assert!(!candidates.is_empty());
        let selected_surface = candidates[0].as_str().expect("candidate text").to_owned();

        let clicked = unsafe { take_json(kotoha_session_select_candidate(session, 0)) };
        assert_ne!(clicked["revision"], typed["revision"]);
        assert_eq!(clicked["mode"], "Selecting");
        assert_eq!(clicked["pending_romaji"], "");
        assert_eq!(clicked["display_text"], selected_surface.as_str());
        assert!(
            !clicked["candidates"]
                .as_array()
                .expect("candidates")
                .is_empty()
        );
        let committed = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(committed["text"], selected_surface.as_str());

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn invalid_live_candidate_click_keeps_script_and_neural_request_state() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);

        let session = session_for(engine);
        unsafe { type_text(session, "kyou") };
        unsafe { take_json(kotoha_session_convert_script(session, 1)) };
        let clicked = unsafe { kotoha_session_select_candidate(session, 999) };
        assert!(clicked.is_null(), "invalid index must return NULL");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "キョウ");
        unsafe { kotoha_session_free(session) };

        let session = unsafe { neural_session(engine) };
        unsafe { type_text(session, "kyouha") };
        let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
        let id = request["revision"].as_u64().unwrap();
        let clicked = unsafe { kotoha_session_select_candidate(session, 999) };
        assert!(clicked.is_null(), "invalid index must return NULL");
        let surface = CString::new("今日は雨").unwrap();
        let applied = unsafe { kotoha_session_apply_neural(session, id, surface.as_ptr()) };
        assert!(
            !applied.is_null(),
            "the invalid click did not cancel the request"
        );
        unsafe { kotoha_string_free(applied) };
        unsafe { kotoha_session_free(session) };

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn valid_manual_candidate_choice_discards_the_pending_neural_result() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            type_text(session, "kyou");
            take_json(kotoha_session_convert_fast(session));
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let selected = take_json(kotoha_session_select_candidate(session, 1));
            assert_eq!(preedit_text(&selected), "京");
            let stale = CString::new("鏡").unwrap();
            assert!(kotoha_session_apply_neural(session, id, stale.as_ptr()).is_null());
            assert_eq!(current_view(session)["display_text"], "京");
            assert!(kotoha_session_prepare_neural(session).is_null());
            assert_eq!(take_json(kotoha_session_commit(session))["text"], "京");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn space_cycles_neural_presentation_exactly_like_down() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let mut down_view = None;
        for advance in [kotoha_session_next_candidate, kotoha_session_convert_fast] {
            let session = unsafe { neural_session(engine) };
            set_left_context(session, "あめが");
            unsafe { type_text(session, "kyou") };
            unsafe { take_json(kotoha_session_convert_fast(session)) };
            let request = parse_neural_request(unsafe { kotoha_session_prepare_neural(session) });
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("教").unwrap();
            let previewed =
                unsafe { take_json(kotoha_session_apply_neural(session, id, surface.as_ptr())) };
            assert_eq!(previewed["candidates"][0], "教");
            assert_eq!(previewed["candidates"][1], "今日");

            let advanced = unsafe { take_json(advance(session)) };
            assert_eq!(advanced["display_text"], "今日");
            assert_eq!(focused_candidate(&advanced), "今日");
            if let Some(down_view) = &down_view {
                assert_eq!(&advanced, down_view, "Space and Down produce the same view");
            } else {
                down_view = Some(advanced);
            }
            unsafe { kotoha_session_free(session) };
        }
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn live_style_live_composing_shows_auto_conversion_and_predictive_popup() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = session_for(engine);
        let typed = unsafe { type_text(session, "kyouha") };
        assert_eq!(typed["mode"], "LiveComposing");
        assert_eq!(typed["display_text"], "今日は");
        assert_eq!(typed["candidate_index"], Value::Null);
        assert_eq!(typed["candidates"][0], "今日は");
        assert!(candidate_position(&typed, "京は").is_some());
        assert!(candidate_position(&typed, "キョウハ").is_some());

        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        assert_eq!(converted["mode"], "Selecting");
        assert!(
            !converted["candidates"]
                .as_array()
                .expect("candidates")
                .is_empty()
        );
        unsafe { take_json(kotoha_session_reset(session)) };
        unsafe { enable_interruptive_features(session) };

        let predictive = unsafe { type_text(session, "yoroshi") };
        assert_eq!(predictive["mode"], "LiveComposing");
        assert!(
            candidate_position(&predictive, "よろしくお願いします").is_some(),
            "the live popup carries sentence completions: {}",
            predictive["candidates"]
        );
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn tab_prioritizes_visible_extensions_and_rejects_dictionary_rewrites() {
        let mut entries = fixture_entries();
        for (reading, surface, cost) in [
            ("きょうはじめ", "今日始め", 10),
            ("きょうはね", "今日はね", 100),
            ("きたな", "汚", 10),
            ("あしたかたかみ", "足高たかみ", 10),
            ("きょうも", "今日も", 0),
            ("きょうもと", "京本", 10),
            ("とうきょう", "東京", 0),
            ("とうきょうえき", "東京駅", 10),
        ] {
            entries.push(InputEntry::new(reading, surface, 1, 1, cost));
        }
        let path = fixture_with_entries(entries);
        for style in [CompositionStyle::Live, CompositionStyle::Mozc] {
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);
            unsafe {
                enable_interruptive_features(session);
                for (keys, expected) in [
                    ("kyouha", "今日はね"),
                    ("toukyou", "東京駅"),
                    ("otsukare", "お疲れ様です"),
                    ("henka", "変換"),
                ] {
                    let view = type_text(session, keys);
                    assert_eq!(view["tab_completion"], expected, "{view}");
                    assert_eq!(
                        take_json(kotoha_session_tab_complete(session))["display_text"],
                        expected
                    );
                    take_json(kotoha_session_reset(session));
                }
                for (keys, rejected) in
                    [("kita", "汚"), ("ashita", "足高たかみ"), ("kyoumo", "京本")]
                {
                    let view = type_text(session, keys);
                    assert!(candidate_position(&view, rejected).is_some(), "{view}");
                    assert!(view["tab_completion"].is_null(), "{view}");
                    assert!(kotoha_session_tab_complete(session).is_null());
                    take_json(kotoha_session_reset(session));
                }
                let mut config = (*session).config.clone();
                config.max_candidates = 2;
                (*session).apply_runtime_config(config);
                let capped = type_text(session, "kyouha");
                assert!(candidate_position(&capped, "今日はね").is_none());
                assert!(capped["tab_completion"].is_null(), "{capped}");
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tab_dictionary_completion_requires_a_safe_focus_and_trailing_cursor() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        unsafe {
            enable_interruptive_features(session);
            let typed = type_text(session, "henka");
            assert_eq!(typed["tab_completion"], "変換");
            let moved = take_json(kotoha_session_move_cursor(session, -1));
            assert!(moved["tab_completion"].is_null());
            assert!(kotoha_session_tab_complete(session).is_null());
            take_json(kotoha_session_move_cursor(session, 1));
            kotoha_session_set_context(
                session,
                c"editor".as_ptr(),
                c"token: sk-proj-abcdefghijklmnopqrstuvwxyz".as_ptr(),
                false,
            );
            assert!(current_view(session)["tab_completion"].is_null());
            assert!(kotoha_session_tab_complete(session).is_null());
            assert_eq!(current_view(session)["raw_ascii"], "henka");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tab_selects_the_visible_completion_and_escape_restores_the_prefix() {
        let path = fixture_path();
        for style in [CompositionStyle::Mozc, CompositionStyle::Live] {
            let engine = engine_for_style(&path, None, style);
            let session = session_for(engine);
            unsafe {
                enable_interruptive_features(session);
                let live = type_text(session, "ohayou");
                assert_eq!(live["tab_completion"], "おはようございます");
                let selected = take_json(kotoha_session_tab_complete(session));
                assert_eq!(selected["mode"], "Selecting");
                assert_eq!(selected["display_text"], live["tab_completion"]);
                assert!(selected["tab_completion"].is_null());
                let restored = take_json(kotoha_session_escape(session));
                assert_eq!(restored["raw_ascii"], "ohayou");
                assert_eq!(restored["reading"], "おはよう");
                assert_eq!(restored["display_text"], restored["reading"]);
                assert!(restored["tab_completion"].is_null());
                take_json(kotoha_session_backspace(session));
                let retyped = type_text(session, "u");
                assert_eq!(retyped["tab_completion"], live["tab_completion"]);
                take_json(kotoha_session_tab_complete(session));
                let committed = take_json(kotoha_session_commit(session));
                assert_eq!(committed["text"], live["tab_completion"]);
                assert_eq!(committed["reading"], "おはようございます");

                let pending = type_text(session, "ohayouk");
                assert!(pending["tab_completion"].is_null());
                assert!(kotoha_session_tab_complete(session).is_null());
                assert_eq!(current_view(session)["raw_ascii"], "ohayouk");
                take_json(kotoha_session_backspace(session));
                let mut config = (*session).config.clone();
                config.enable_tab_completion = false;
                (*session).apply_runtime_config(config);
                assert!(current_view(session)["tab_completion"].is_null());
                assert!(kotoha_session_tab_complete(session).is_null());
                kotoha_session_free(session);
                kotoha_engine_free(engine);
            }
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn tab_cycles_the_visible_candidates_without_editing_the_reading() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = session_for(engine);
        unsafe {
            assert!(kotoha_session_tab_complete(ptr::null_mut()).is_null());
            assert!(kotoha_session_tab_complete(session).is_null());
            assert!(kotoha_session_prev_candidate(session).is_null());
            type_text(session, "k");
            assert!(kotoha_session_tab_complete(session).is_null());
            assert!(kotoha_session_prev_candidate(session).is_null());
            take_json(kotoha_session_reset(session));

            let live = type_text(session, "kyou");
            let choices = live["candidates"].as_array().unwrap();
            assert!(choices.len() > 1);
            take_json(kotoha_session_prev_candidate(session));
            for (index, choice) in choices.iter().enumerate().cycle().take(2 * choices.len()) {
                let view = take_json(kotoha_session_tab_complete(session));
                assert_eq!(view["mode"], "Selecting");
                assert_eq!(view["candidate_index"], index);
                assert_eq!(view["display_text"], *choice);
                assert_eq!(view["reading"], live["reading"]);
                assert_eq!(view["raw_ascii"], live["raw_ascii"]);
                assert_eq!(view["candidates"], live["candidates"]);
                assert!(view["tab_completion"].is_null());
            }
            let previous = take_json(kotoha_session_prev_candidate(session));
            assert_eq!(previous["display_text"], choices[choices.len() - 2]);
            take_json(kotoha_session_escape(session));
            let selection = take_json(kotoha_session_prev_candidate(session));
            assert_eq!(selection["mode"], "Selecting");
            assert_eq!(selection["display_text"], *choices.last().unwrap());
            assert_eq!(selection["reading"], live["reading"]);

            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn embedding_predictions_are_selectable_during_composition() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        let prediction = "おはようございます";
        unsafe {
            let mut config = (*session).config.clone();
            config.enable_predictions = false;
            config.enable_tab_completion = false;
            config.enable_embedding_prediction = false;
            (*session).apply_runtime_config(config.clone());
            let typed = type_text(session, "ohayou");
            assert!(candidate_position(&typed, prediction).is_none());

            config.enable_embedding_prediction = true;
            (*session).apply_runtime_config(config.clone());
            let live = current_view(session);
            let index = candidate_position(&live, prediction).expect("embedding in the live popup");
            assert!(live["tab_completion"].is_null());
            let selected = take_json(kotoha_session_select_candidate(session, index));
            assert_eq!(selected["display_text"], prediction);
            assert_eq!(selected["reading"], live["reading"]);
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], prediction);
            assert_eq!(commit["reading"], prediction);

            type_text(session, "ohayou");
            let selecting = take_json(kotoha_session_convert_fast(session));
            let index = candidate_position(&selecting, prediction).expect("embedding after Space");
            let selected = take_json(kotoha_session_select_candidate(session, index));
            assert_eq!(selected["candidate_index"], index);
            assert_eq!(selected["display_text"], prediction);
            assert_eq!(selected["candidates"], selecting["candidates"]);
            let cycled = take_json(kotoha_session_tab_complete(session));
            assert_eq!(
                cycled["candidate_index"],
                (index + 1) % selecting["candidates"].as_array().unwrap().len()
            );
            let selected_again = take_json(kotoha_session_prev_candidate(session));
            assert_eq!(selected_again["display_text"], prediction);
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], prediction);
            assert_eq!(commit["reading"], prediction);

            config.max_candidates = 1;
            (*session).apply_runtime_config(config);
            let capped = type_text(session, "ohayou");
            assert_eq!(capped["candidates"].as_array().unwrap().len(), 1);
            assert!(candidate_position(&capped, prediction).is_none());

            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn persisted_bigrams_are_offered_once_and_tab_passes_through_in_direct_mode() {
        let path = fixture_path();
        let history_path = temp_path("tab-history", "sqlite");
        let mut history = HistoryDb::open(&history_path).unwrap();
        let prediction = "雨雲レーダー";
        history
            .record_bigram("今日", "あまぐもれーだー", prediction, AppDomain::General)
            .unwrap();
        drop(history);
        let engine = engine_for(&path, Some(history_path.clone()));
        let session = session_for(engine);
        unsafe {
            enable_interruptive_features(session);
            let mut config = (*session).config.clone();
            config.enable_predictions = false;
            (*session).apply_runtime_config(config);
            (*session)
                .embedding
                .observe_transition("今日", "あまぐもれーだー", prediction);
            kotoha_session_set_context(session, c"editor".as_ptr(), c"今日".as_ptr(), false);
            assert!(kotoha_session_tab_complete(session).is_null());
            let live = type_text(session, "a");
            let candidates = live["candidates"].as_array().unwrap();
            assert_eq!(
                candidates
                    .iter()
                    .filter(|surface| *surface == prediction)
                    .count(),
                1
            );
            kotoha_session_set_context(session, c"editor".as_ptr(), c"".as_ptr(), true);
            assert!(kotoha_session_tab_complete(session).is_null());
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        fs::remove_file(history_path).unwrap();
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn mozc_live_candidate_click_enters_selection_with_that_whole_sentence() {
        let path = fixture_path();
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = session_for(engine);
        let typed = unsafe { type_text(session, "kyou") };
        let index = candidate_position(&typed, "京").expect("京 is a live suggestion");
        let selected = unsafe { take_json(kotoha_session_select_candidate(session, index)) };
        assert_eq!(selected["mode"], "Selecting");
        assert_eq!(selected["display_text"], "京");
        let commit = unsafe { take_json(kotoha_session_commit(session)) };
        assert_eq!(commit["text"], "京");
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn neural_surface_equal_to_lattice_preserves_multi_segment_breakdown() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe { type_text(session, "kyouhaame") };
        let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
        let lattice = converted["display_text"]
            .as_str()
            .expect("lattice surface")
            .to_owned();
        let segments = converted["segments"].as_array().expect("segments").len();
        assert!(segments > 1);
        let revision = converted["revision"].as_u64().expect("revision");
        assert!(unsafe { &mut *session }.adopt_neural_surface(revision, lattice.clone()));
        let view = current_view(session);
        assert_eq!(view["display_text"], lattice);
        assert_eq!(
            view["segments"].as_array().expect("segments").len(),
            segments,
            "an identical neural surface must not crush the segment breakdown"
        );
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn history_toggle_controls_database_creation_and_live_reopening() {
        let path = fixture_path();
        let history_root = temp_path("history-toggle-dir", "d");
        let history_file = history_root.join("nested").join("history.db");
        let _ = fs::remove_dir_all(&history_root);
        let mut engine_value =
            KotohaEngine::open(&path, Some(history_file.clone()), None).expect("engine opens");
        engine_value.config.enable_history = false;
        let engine = Box::into_raw(Box::new(engine_value));
        let session = session_for(engine);
        set_app(session, "test-app");

        unsafe { type_text(session, "kyou") };
        unsafe { kotoha_session_commit(session) };
        assert!(
            !history_file.exists(),
            "disabled history must not create a database file"
        );

        unsafe {
            (*session).apply_runtime_config(KotohaConfig {
                enable_history: true,
                ..KotohaConfig::default()
            });
        }
        unsafe { type_text(session, "kyou") };
        unsafe { kotoha_session_commit(session) };
        assert!(
            history_file.exists(),
            "re-enabled history opens the persistent database lazily"
        );

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_dir_all(history_root);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn automatic_config_reload_updates_runtime_prefs_and_romaji_options() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        set_app(session, "test-app");
        let config_file = temp_path("live-config", "json");
        fs::write(
            &config_file,
            r#"{
                "romaji_numeric_punctuation": false,
                "auto_commit_on_focus_out": false,
                "max_candidates": 4
            }"#,
        )
        .expect("config fixture writes");

        {
            let session_mut = unsafe { &mut *session };
            session_mut.config_path = Some(config_file.clone());
            session_mut.config_fingerprint = None;
            session_mut.last_config_check = Instant::now()
                .checked_sub(Duration::from_millis(600))
                .unwrap();
            session_mut.maybe_reload_config();
            assert_eq!(session_mut.config.max_candidates, 4);
            assert!(!session_mut.config.auto_commit_on_focus_out);
            assert!(!session_mut.config.romaji_numeric_punctuation);
        }

        let view = unsafe { type_text(session, "3.14") };
        assert_eq!(view["reading"], "3。14");
        assert_eq!(view["runtime_prefs"]["max_candidates"], 4);
        assert_eq!(view["runtime_prefs"]["auto_commit_on_focus_out"], false);

        let _ = fs::remove_file(config_file);
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
    }

    #[test]
    fn corrupt_config_reload_leaves_runtime_config_untouched() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        let config_file = temp_path("corrupt-live-config", "json");
        fs::write(
            &config_file,
            r#"{"max_candidates": 4, "auto_commit_on_focus_out": false}"#,
        )
        .expect("valid config fixture writes");

        {
            let session_mut = unsafe { &mut *session };
            session_mut.config_path = Some(config_file.clone());
            session_mut.config_fingerprint = None;
            assert!(session_mut.reload_config());
            assert_eq!(session_mut.config.max_candidates, 4);
            assert!(!session_mut.config.auto_commit_on_focus_out);

            let before = session_mut.config.clone();
            fs::write(
                &config_file,
                "{ half-written json with a deliberately different length {}",
            )
            .expect("corrupt config fixture writes");
            assert!(
                !session_mut.reload_config(),
                "corrupt JSON is reported as no successful reload"
            );
            assert_eq!(
                session_mut.config, before,
                "corrupt JSON leaves the live runtime configuration untouched"
            );

            fs::remove_file(&config_file).expect("remove config fixture");
            assert!(session_mut.reload_config());
            assert_eq!(
                session_mut.config.max_candidates,
                KotohaConfig::default().max_candidates,
                "deleting the watched file cleanly restores defaults"
            );
        }

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(config_file);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn prediction_datetime_and_candidate_limit_settings_shape_live_suggestions() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);
        set_app(session, "test-app");
        unsafe {
            (*session).apply_runtime_config(KotohaConfig {
                enable_predictions: false,
                enable_datetime_candidates: false,
                max_candidates: 3,
                ..KotohaConfig::default()
            });
        }

        let view = unsafe { type_text(session, "kyou") };
        let candidates = view["candidates"].as_array().expect("candidates");
        assert!(candidates.len() <= 3);
        assert!(!candidates.iter().any(|candidate| {
            candidate
                .as_str()
                .is_some_and(|surface| surface.contains('/'))
        }));

        unsafe {
            kotoha_session_reset(session);
            (*session).apply_runtime_config(KotohaConfig {
                enable_predictions: true,
                enable_datetime_candidates: true,
                max_candidates: 9,
                ..KotohaConfig::default()
            });
        }
        let view = unsafe { type_text(session, "kyou") };
        let candidates = view["candidates"].as_array().expect("candidates");
        assert!(candidates.iter().any(|candidate| {
            candidate
                .as_str()
                .is_some_and(|surface| surface.contains('/'))
        }));

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
    }

    #[test]
    fn neural_guard_preserves_aizuchi_demonstratives_and_single_kana() {
        for (reading, lattice, surface) in [
            ("はい", "はい", "配"),
            ("はい", "はい", "灰"),
            ("はい", "はい", "杯"),
            ("はい。", "はい。", "配。"),
            ("うん", "うん", "運"),
            ("そう", "そう", "双"),
            ("ほんと", "ほんと", "本と"),
            ("あと", "あと", "跡"),
            ("それ", "それ", "ソレ"),
            ("あれ", "あれ", "アレ"),
            ("まじで", "まじで", "本気で"),
            ("まじ", "マジ", "本気"),
            ("も", "も", "藻"),
            ("に", "に", "2"),
            ("か", "か", "化"),
        ] {
            assert_eq!(
                sanitize_neural_surface(reading, lattice, surface),
                None,
                "{reading} must not become {surface}"
            );
        }
        assert_eq!(
            sanitize_neural_surface("はい", "はい", "はい"),
            Some("はい".to_owned())
        );
        assert_eq!(
            sanitize_neural_surface("きょう", "今日", "今日"),
            Some("今日".to_owned())
        );
    }

    #[test]
    fn ffi_commit_learning_skips_uncorrected_noise_but_keeps_corrections() {
        let path = fixture_path();
        let history = temp_path("learning", "sqlite");
        let engine = engine_for(&path, Some(history.clone()));
        let session = session_for(engine);
        set_app(session, "test-app");

        unsafe {
            let session = &mut *session;
            session.record_commit("に", "2", false);
            session.record_commit("はい。", "配。", false);
            session.record_commit("。", "。", false);
            session.record_commit("r", "r", false);
            let context = session.context.as_mut().expect("context");
            assert_eq!(context.history().entry_count().expect("count"), 0);

            session.record_commit("に", "2", true);
            let context = session.context.as_mut().expect("context");
            assert_eq!(context.history().entry_count().expect("count"), 1);
            let snapshot = context.build_snapshot("に").expect("snapshot");
            assert_eq!(snapshot.dynamic_entries[0].surface, "2");
            assert!(
                snapshot
                    .history_boosts
                    .contains_key(&("に".to_owned(), "2".to_owned()))
            );
        }

        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(&history);
        let _ = fs::remove_file(history.with_extension("sqlite-wal"));
        let _ = fs::remove_file(history.with_extension("sqlite-shm"));
    }

    #[test]
    fn uncontextualized_short_reading_keeps_the_dictionary_word_over_segmentation() {
        let mut entries = fixture_entries();
        for (reading, surface, cost) in [
            ("はし", "橋", 0),
            ("はし", "箸", 100),
            ("は", "は", 0),
            ("し", "市", 0),
        ] {
            entries.push(InputEntry::new(reading, surface, 1, 1, cost));
        }
        let path = fixture_with_entries(entries);
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            type_text(session, "hashi");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(converted["display_text"], "橋");
            assert_eq!(converted["candidates"][0], "橋");

            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("は市").unwrap();
            assert!(
                kotoha_session_apply_neural(session, id, surface.as_ptr()).is_null(),
                "はし stays one dictionary word instead of becoming は + 市"
            );
            let kept = current_view(session);
            assert_eq!(kept["display_text"], "橋");
            assert_eq!(focused_candidate(&kept), "橋");
            assert_eq!(kept["segments"].as_array().expect("segments").len(), 1);
            assert!(
                candidate_position(&kept, "箸").is_some(),
                "the other dictionary words stay selectable: {kept}"
            );
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], "橋");
            assert_eq!(commit["was_corrected"], false);
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn uncontextualized_short_reading_keeps_the_dictionary_word_over_a_rival_spelling() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            type_text(session, "kyou");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(converted["display_text"], "今日");

            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let rival = CString::new("京").unwrap();
            assert!(kotoha_session_apply_neural(session, id, rival.as_ptr()).is_null());

            let kept = current_view(session);
            assert_eq!(kept["display_text"], "今日");
            let index = candidate_position(&kept, "京").expect("京 stays selectable");
            let selected = take_json(kotoha_session_select_candidate(session, index));
            assert_eq!(
                selected["display_text"], "京",
                "choosing the rival spelling by hand still works"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn short_reading_neural_surface_still_applies_with_explicit_context() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        set_left_context(session, "あめが");
        unsafe {
            type_text(session, "kyou");
            take_json(kotoha_session_convert_fast(session));
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(request["context"], "あめが");
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("京").unwrap();
            let applied = take_json(kotoha_session_apply_neural(session, id, surface.as_ptr()));
            assert_eq!(
                applied["display_text"], "京",
                "context is what the model is for, even on a short reading"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn short_reading_neural_surface_may_extend_the_dictionary_word() {
        let path = fixture_path();
        let engine = mozc_conversion_neural_engine_for(&path, None);
        let session = unsafe { neural_session(engine) };
        unsafe {
            type_text(session, "kyou");
            take_json(kotoha_session_convert_fast(session));
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("今日は").unwrap();
            let applied = take_json(kotoha_session_apply_neural(session, id, surface.as_ptr()));
            assert_eq!(
                applied["display_text"], "今日は",
                "an extension keeps 今日, so it is not a lost word"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn learned_short_word_survives_the_next_neural_conversion() {
        let dict = fixture_path();
        let history = temp_path("short-word-history", "db");
        let engine = mozc_conversion_neural_engine_for(&dict, Some(history.clone()));
        let session = unsafe { neural_session(engine) };
        set_app(session, "editor");
        unsafe {
            type_text(session, "kyou");
            let converted = take_json(kotoha_session_convert_fast(session));
            let index = candidate_position(&converted, "京").expect("京 is a candidate");
            take_json(kotoha_session_select_candidate(session, index));
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], "京");
            kotoha_session_free(session);

            let session = neural_session(engine);
            set_app(session, "editor");
            type_text(session, "kyou");
            let reconverted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(
                reconverted["display_text"], "京",
                "the learned choice stays the dictionary top"
            );
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let rival = CString::new("今日").unwrap();
            assert!(kotoha_session_apply_neural(session, id, rival.as_ptr()).is_null());
            assert_eq!(current_view(session)["display_text"], "京");
            let commit = take_json(kotoha_session_commit(session));
            assert_eq!(commit["text"], "京");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(dict);
        let _ = fs::remove_file(&history);
        let _ = fs::remove_file(history.with_extension("sqlite-wal"));
        let _ = fs::remove_file(history.with_extension("sqlite-shm"));
    }

    #[test]
    fn live_preedit_of_a_dictionary_word_still_shows_the_neural_surface() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("きょうは", "今日は", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for_style(&path, None, CompositionStyle::Live);
        let session = unsafe { neural_session(engine) };
        unsafe {
            let typed = type_text(session, "kyouha");
            assert_eq!(typed["mode"], "LiveComposing");
            assert_eq!(typed["display_text"], "今日は");
            let request = parse_neural_request(kotoha_session_prepare_neural(session));
            let id = request["revision"].as_u64().unwrap();
            let surface = CString::new("京は").unwrap();
            let previewed = take_json(kotoha_session_apply_neural(session, id, surface.as_ptr()));
            assert_eq!(
                previewed["display_text"], "京は",
                "the live preedit keeps its preview; only Space picks the dictionary word"
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn default_dict_path_is_always_an_absolute_mozc_dictionary() {
        let ptr = kotoha_default_dict_path();
        assert!(!ptr.is_null());
        let path = unsafe { CString::from_raw(ptr) };
        let path = path.to_str().expect("utf-8 path");
        assert!(
            std::path::Path::new(path).is_absolute(),
            "{path} is absolute"
        );
        assert!(path.ends_with("mozc.kdict"), "{path} names the dictionary");
        assert!(!unsafe { kotoha_engine_has_neural(ptr::null()) });
    }
    #[test]
    fn typo_corrections_are_visible_in_live_and_convert_fast_popups() {
        let mut entries = Vec::new();
        for (reading, surface) in [
            ("やっぱり", "やっぱり"),
            ("よろしく", "よろしく"),
            ("しゃしん", "写真"),
            ("こんにちは", "こんにちは"),
            ("ありがとう", "ありがとう"),
            ("おはよう", "おはよう"),
        ] {
            entries.push(InputEntry::new(reading, surface, 1, 1, 100));
        }
        for reading in [
            "や", "ぱり", "よろ", "くし", "しや", "しん", "こん", "いち", "は", "わ", "あり", "た",
            "おう", "おは", "ゆお",
        ] {
            entries.push(InputEntry::new(reading, reading, 1, 1, 5_000));
        }
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);

        for (input, expected) in [
            ("yapari", "やっぱり"),
            ("yorokusi", "よろしく"),
            ("siyasinn", "写真"),
            ("konnitiha", "こんにちは"),
            ("konnichiha", "こんにちは"),
            ("konnitiwa", "こんにちは"),
            ("arigtaou", "ありがとう"),
            ("ohayuo", "おはよう"),
        ] {
            let session = session_for(engine);
            let typed = unsafe { type_text(session, input) };
            let live_rank = candidate_position(&typed, expected)
                .unwrap_or_else(|| panic!("{input} live popup misses {expected}: {typed}"));
            assert!(live_rank < 9, "{input} live rank {live_rank}");

            let converted = unsafe { take_json(kotoha_session_convert_fast(session)) };
            let converted_rank = candidate_position(&converted, expected).unwrap_or_else(|| {
                panic!("{input} convert_fast popup misses {expected}: {converted}")
            });
            assert!(
                converted_rank < 9,
                "{input} convert_fast rank {converted_rank}"
            );
            unsafe { kotoha_session_free(session) };
        }

        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn hex_commands_commit_literally_on_enter_and_convert_after_space() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        for (keys, decimal) in [("0x1f", "31"), ("0x12f", "303"), ("0x1b", "27")] {
            let session = session_for(engine);
            unsafe {
                let mut config = (*session).config.clone();
                config.enable_convenience_conversions = true;
                (*session).apply_runtime_config(config);
                let live = type_text(session, keys);
                assert_eq!(live["display_text"], keys, "{live}");
                assert!(candidate_position(&live, decimal).is_some(), "{live}");
                let commit = take_json(kotoha_session_commit(session));
                assert_eq!(commit["text"], keys);

                type_text(session, keys);
                let converted = take_json(kotoha_session_convert_fast(session));
                assert_eq!(converted["display_text"], decimal, "{converted}");
                let commit = take_json(kotoha_session_commit(session));
                assert_eq!(commit["text"], decimal);
                kotoha_session_free(session);
            }
        }
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn generated_guid_never_leaks_into_subsequent_history_context_key() {
        let path = fixture_path();
        let history_path = temp_path("guid-context-isolation", "sqlite");
        let engine = engine_for(&path, Some(history_path.clone()));
        let session = session_for(engine);
        let guid: String;
        unsafe {
            let mut config = (*session).config.clone();
            config.enable_convenience_conversions = true;
            (*session).apply_runtime_config(config);
            set_app(session, "editor");
            type_text(session, "guid");
            take_json(kotoha_session_convert_fast(session));
            guid = take_json(kotoha_session_commit(session))["text"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!(guid.len(), 36);
            assert!((*session).previous_committed_surface.is_none());

            type_text(session, "kyou");
            take_json(kotoha_session_commit(session));
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let history = HistoryDb::open(&history_path).unwrap();
        let first_part = guid.split('-').next().unwrap();
        let entries = history.list_entries("", 100).unwrap();
        assert!(entries.iter().all(|e| e.surface != guid), "{entries:?}");
        assert!(
            history
                .predict_next_words(first_part, "きょう", AppDomain::General, 8)
                .unwrap()
                .is_empty()
        );
        let result = history
            .query_for_reading("きょう", first_part, AppDomain::General, 8)
            .unwrap();
        assert!(result.matches.iter().all(|m| m.affinity == 0), "{result:?}");
        drop(history);
        let _ = fs::remove_file(history_path);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn escape_after_mid_composition_edit_preserves_kanna() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("か", "か", 1, 1, 0));
        entries.push(InputEntry::new("な", "な", 1, 1, 0));
        entries.push(InputEntry::new("かん", "感", 1, 1, 0));
        entries.push(InputEntry::new("かんな", "鉋", 1, 1, 0));
        entries.push(InputEntry::new("あ", "あ", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for_style(&path, None, CompositionStyle::Mozc);
        let session = session_for(engine);

        unsafe {
            type_text(session, "kana");
            take_json(kotoha_session_move_cursor(session, -1));
            type_text(session, "n");
            take_json(kotoha_session_convert_fast(session));
            let escaped = take_json(kotoha_session_escape(session));
            assert_eq!(escaped["mode"], "LiveComposing", "{escaped}");
            assert_eq!(escaped["display_text"], "かんな", "{escaped}");
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "かんな", "{committed}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn f6_and_f7_after_mid_composition_pending_n_flush_at_caret() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("か", "か", 1, 1, 0));
        entries.push(InputEntry::new("な", "な", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);

        for (kind, expected) in [(0, "かんな"), (1, "カンナ"), (2, "ｶﾝﾅ")] {
            let session = session_for(engine);
            unsafe {
                type_text(session, "kana");
                take_json(kotoha_session_move_cursor(session, -1));
                type_text(session, "n");
                let scripted = take_json(kotoha_session_convert_script(session, kind));
                assert_eq!(scripted["display_text"], expected, "kind={kind}: {scripted}");
                assert_eq!(scripted["pending_romaji"], "", "kind={kind}: {scripted}");
                let committed = take_json(kotoha_session_commit(session));
                assert_eq!(committed["text"], expected, "kind={kind}: {committed}");
                assert_eq!(committed["reading"], "かんな", "kind={kind}: {committed}");
                kotoha_session_free(session);
            }
        }

        let session = session_for(engine);
        unsafe {
            type_text(session, "kana");
            take_json(kotoha_session_move_cursor(session, -1));
            type_text(session, "k");
            let scripted = take_json(kotoha_session_convert_script(session, 1));
            assert_eq!(scripted["display_text"], "カkナ", "{scripted}");
            assert_eq!(scripted["cursor_char"], 2, "{scripted}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn segment_navigation_preserves_explicit_f7_script_override() {
        let entries = vec![
            InputEntry::new("きょうは", "今日は", 1, 1, 0),
            InputEntry::new("てんきです", "天気です", 1, 1, 0),
            InputEntry::new("てんきです", "転機です", 1, 1, 100),
        ];
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            type_text(session, "kyouhatenkidesu");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert!(
                converted["segments"].as_array().unwrap().len() >= 2,
                "{converted}"
            );
            let scripted = take_json(kotoha_session_convert_script(session, 1));
            assert_eq!(scripted["display_text"], "キョウハ天気です", "{scripted}");
            let moved = take_json(kotoha_session_next_segment(session));
            assert_eq!(moved["focused_segment"], 1, "{moved}");
            assert_eq!(moved["display_text"], "キョウハ天気です", "{moved}");
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "キョウハ天気です", "{committed}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn noop_resize_preserves_live_candidate_presentation_metadata() {
        let entries = vec![
            InputEntry::new("にほんご", "日本後", 1, 1, 0),
            InputEntry::new("にほんご", "日本語", 1, 1, 100),
        ];
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            let mut config = (*session).config.clone();
            config.auto_commit_on_candidate_pick = false;
            (*session).apply_runtime_config(config);
            let live = type_text(session, "nihongo");
            let wrong_idx = candidate_position(&live, "日本後").expect("日本後 candidate");
            let picked = take_json(kotoha_session_select_candidate(session, wrong_idx));
            assert_eq!(picked["display_text"], "日本後", "{picked}");
            let right_idx = candidate_position(&picked, "日本語").expect("日本語 candidate");
            let resized = take_json(kotoha_session_resize_segment(session, 1));
            assert_eq!(resized["display_text"], "日本後", "{resized}");
            assert_eq!(
                candidate_position(&resized, "日本語"),
                Some(right_idx),
                "{resized}"
            );
            let reselected = take_json(kotoha_session_select_candidate(session, right_idx));
            assert_eq!(reselected["display_text"], "日本語", "{reselected}");
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "日本語", "{committed}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn f9_and_f10_convert_japanese_readings_from_raw_ascii() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("かな", "仮名", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);

        for (kind, expected) in [(3, "ｋａｎａ"), (4, "kana")] {
            let session = session_for(engine);
            unsafe {
                type_text(session, "kana");
                let view = take_json(kotoha_session_convert_script(session, kind));
                assert_eq!(view["display_text"], expected, "live kind={kind}: {view}");
                let committed = take_json(kotoha_session_commit(session));
                assert_eq!(committed["text"], expected, "live kind={kind}: {committed}");

                type_text(session, "kana");
                take_json(kotoha_session_convert_fast(session));
                let sel_view = take_json(kotoha_session_convert_script(session, kind));
                assert_eq!(
                    sel_view["display_text"], expected,
                    "selecting kind={kind}: {sel_view}"
                );
                let sel_committed = take_json(kotoha_session_commit(session));
                assert_eq!(
                    sel_committed["text"], expected,
                    "selecting kind={kind}: {sel_committed}"
                );
                kotoha_session_free(session);
            }
        }
        unsafe { kotoha_engine_free(engine) };
        let _ = fs::remove_file(path);
    }

    #[test]
    fn escape_after_f7_in_live_composing_reverts_to_hiragana_first() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            type_text(session, "kyou");
            let f7 = take_json(kotoha_session_convert_script(session, 1));
            assert_eq!(f7["display_text"], "キョウ", "{f7}");
            let first = take_json(kotoha_session_escape(session));
            assert_eq!(first["mode"], "LiveComposing", "{first}");
            assert_eq!(first["display_text"], "きょう", "{first}");
            let second = take_json(kotoha_session_escape(session));
            assert_eq!(second["mode"], "Direct", "{second}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn punctuation_preserves_script_override_and_delayed_live_preview() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("にほんご", "日本語", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            type_text(session, "nihongo");
            take_json(kotoha_session_convert_script(session, 1));
            let comma = take_json(kotoha_session_key_ascii(session, b','));
            assert_eq!(comma["display_text"], "ニホンゴ、", "{comma}");
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "ニホンゴ、", "{committed}");

            (*session).live_conversion_delay = Duration::from_millis(0);
            type_text(session, "kyou");
            let preview = take_json(view_json_ptr(session));
            assert_eq!(preview["display_text"], "今日", "{preview}");
            let period = take_json(kotoha_session_key_ascii(session, b'.'));
            assert_eq!(period["display_text"], "今日。", "{period}");
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "今日。", "{committed}");

            type_text(session, "z");
            let ellipsis = take_json(kotoha_session_key_ascii(session, b'.'));
            assert_eq!(ellipsis["display_text"], "…", "{ellipsis}");
            kotoha_session_reset(session);
            type_text(session, "github");
            let domain = take_json(kotoha_session_key_ascii(session, b'.'));
            assert_eq!(domain["display_text"], "github.", "{domain}");

            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    unsafe fn view_json_ptr(session: *mut KotohaSession) -> *mut c_char {
        string_or_null(view_json(unsafe { &mut *session }, false))
    }

    #[test]
    fn selection_candidate_cap_honors_max_candidates_9() {
        let mut entries = Vec::new();
        for i in 0..20 {
            entries.push(InputEntry::new("きょう", format!("候{i}"), 1, 1, i as i16 * 10));
        }
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            let mut config = (*session).config.clone();
            config.max_candidates = 9;
            (*session).apply_runtime_config(config);
            type_text(session, "kyou");
            let converted = take_json(kotoha_session_convert_fast(session));
            let count = converted["candidates"].as_array().unwrap().len();
            assert_eq!(count, 9, "{converted}");

            let mut config = (*session).config.clone();
            config.max_candidates = 12;
            (*session).apply_runtime_config(config);
            kotoha_session_reset(session);
            type_text(session, "kyou");
            let converted = take_json(kotoha_session_convert_fast(session));
            let count = converted["candidates"].as_array().unwrap().len();
            assert_eq!(count, 12, "{converted}");

            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn prev_segment_noop_at_zero_preserves_live_selection_and_was_corrected() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            let live = type_text(session, "kyouha");
            assert!(!live["candidates"].as_array().unwrap().is_empty());
            let selected = take_json(kotoha_session_select_candidate(session, 0));
            let surface = selected["display_text"].as_str().unwrap().to_owned();
            assert!((*session).neural_presentation.is_some());
            let after_left = take_json(kotoha_session_prev_segment(session));
            assert_eq!(after_left["display_text"], surface, "{after_left}");
            assert!((*session).neural_presentation.is_some());
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], surface, "{committed}");
            assert_eq!(committed["was_corrected"], false, "{committed}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn set_context_surrounding_change_invalidates_stale_neural_context() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = unsafe { neural_session(engine) };

        unsafe {
            let app = CString::new("editor").unwrap();
            let old_ctx = CString::new("旧文脈").unwrap();
            let new_ctx = CString::new("新文脈").unwrap();
            kotoha_session_set_context(session, app.as_ptr(), old_ctx.as_ptr(), false);
            type_text(session, "kyouha");
            let req1 = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(req1["context"], "旧文脈", "{req1}");
            let id1 = req1["revision"].as_u64().unwrap();

            kotoha_session_set_context(session, app.as_ptr(), new_ctx.as_ptr(), false);
            let old_surface = CString::new("旧結果").unwrap();
            assert!(kotoha_session_apply_neural(session, id1, old_surface.as_ptr()).is_null());

            let req2 = parse_neural_request(kotoha_session_prepare_neural(session));
            assert_eq!(req2["context"], "新文脈", "{req2}");
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn multi_segment_commit_does_not_record_false_bigrams() {
        let entries = vec![
            InputEntry::new("きょう", "今日", 1, 1, 0),
            InputEntry::new("は", "は", 2, 2, 0),
            InputEntry::new("てんき", "天気", 1, 1, 0),
        ];
        let path = fixture_with_entries(entries);
        let history_path = temp_path("multiseg-bigram", "sqlite");
        let engine = engine_for(&path, Some(history_path.clone()));
        let session = session_for(engine);

        unsafe {
            let mut config = (*session).config.clone();
            config.enable_history = true;
            config.enable_auto_learning = true;
            (*session).apply_runtime_config(config);
            set_app(session, "editor");
            type_text(session, "kyouhatenki");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert!(
                converted["segments"].as_array().unwrap().len() >= 2,
                "{converted}"
            );
            let committed = take_json(kotoha_session_commit(session));
            assert_eq!(committed["text"], "今日は天気");
            assert_eq!(
                (*session).previous_transition_surface.as_deref(),
                Some("今日は天気")
            );
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }

        let history = HistoryDb::open(&history_path).unwrap();
        assert!(
            history
                .predict_next_words("今日は天気", "きょう", AppDomain::General, 8)
                .unwrap()
                .is_empty()
        );
        assert!(
            history
                .predict_next_words("今日", "てんき", AppDomain::General, 8)
                .unwrap()
                .is_empty()
        );
        drop(history);
        let _ = fs::remove_file(history_path);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn www_stays_in_candidates_after_convert() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            type_text(session, "www");
            let converted = take_json(kotoha_session_convert_fast(session));
            assert_eq!(converted["display_text"], "www", "{converted}");
            let idx = candidate_position(&converted, "www");
            assert!(idx.is_some(), "www missing from candidates: {converted}");
            assert!(!kotoha_session_select_candidate(session, idx.unwrap()).is_null());
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn hex_literal_candidates_exclude_kanaized_fallbacks() {
        let path = fixture_path();
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            let mut config = (*session).config.clone();
            config.enable_convenience_conversions = true;
            (*session).apply_runtime_config(config);
            let live = type_text(session, "0xff");
            assert!(candidate_position(&live, "255").is_some(), "{live}");
            for candidate in live["candidates"].as_array().unwrap() {
                let s = candidate.as_str().unwrap();
                assert!(
                    !(s.starts_with("0x") && (s.contains('っ') || s.contains('ッ'))),
                    "bogus hex kana candidate in live: {live}"
                );
            }
            let converted = take_json(kotoha_session_convert_fast(session));
            assert!(candidate_position(&converted, "255").is_some(), "{converted}");
            assert!(candidate_position(&converted, "0xff").is_some(), "{converted}");
            for candidate in converted["candidates"].as_array().unwrap() {
                let s = candidate.as_str().unwrap();
                assert!(
                    !(s.starts_with("0x") && (s.contains('っ') || s.contains('ッ'))),
                    "bogus hex kana candidate in selection: {converted}"
                );
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn datetime_candidates_not_attached_to_particle_segment() {
        let mut entries = fixture_entries();
        entries.push(InputEntry::new("きょうは", "今日は", 1, 1, 0));
        let path = fixture_with_entries(entries);
        let engine = engine_for(&path, None);
        let session = session_for(engine);

        unsafe {
            let mut config = (*session).config.clone();
            config.enable_datetime_candidates = true;
            (*session).apply_runtime_config(config);

            type_text(session, "kyou");
            let standalone = take_json(kotoha_session_convert_fast(session));
            assert!(
                standalone["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|c| c.as_str().is_some_and(|s| s.contains('/'))),
                "standalone きょう should include date: {standalone}"
            );

            kotoha_session_reset(session);
            let (year, month, day, hour, minute) = local_date_time(0).unwrap();
            let date_strings = date_time_candidates_for("きょう", year, month, day, hour, minute);
            let live = type_text(session, "kyouha");
            for view in [live, take_json(kotoha_session_convert_fast(session))] {
                for candidate in view["candidates"].as_array().unwrap() {
                    let s = candidate.as_str().unwrap();
                    assert!(
                        !date_strings.iter().any(|date| s.contains(date)) && !s.contains('/'),
                        "particle segment should not attach date: {view}"
                    );
                }
            }
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }
}
