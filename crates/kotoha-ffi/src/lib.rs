#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString, c_char};
use std::fs::File;
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kotoha_context::{ContextManager, ContextSnapshot, WlPasteProvider};
use kotoha_core::{
    CommitResult, HistoryBoosts, Lexicon, LiveSession, SessionMode, SessionView, hira_to_kata,
    kata_to_hira, romaji_to_hiragana, to_fullwidth, to_halfwidth,
};
use kotoha_dict::{CompiledDict, DictError};
use kotoha_neural::{LlamaEngine, LlamaEngineConfig, PromptFormat, SpeculativeConverter};
use serde_json::Value;

/// Optional GGUF model path; absent means pure Rust-Mozc conversion.
const MODEL_PATH_ENV: &str = "KOTOHA_MODEL_PATH";
/// Overrides the SQLite history location; `:memory:` disables persistence.
const HISTORY_DB_ENV: &str = "KOTOHA_HISTORY_DB";
/// Explicit opt-in for the RAM-only clipboard vocabulary.
const CLIPBOARD_ENV: &str = "KOTOHA_CLIPBOARD_RAG";
/// GPU layers handed to llama.cpp.
const NGL_ENV: &str = "KOTOHA_NGL";
/// Threads handed to llama.cpp.
const THREADS_ENV: &str = "KOTOHA_THREADS";
/// Verifier rounds per explicit conversion.
const NEURAL_MAX_ROUNDS: usize = 3;
/// Sentinel that keeps the history in RAM.
const IN_MEMORY_HISTORY: &str = ":memory:";
/// Minimum spacing between opt-in clipboard reads; the addon calls
/// `set_context` on every key event and `wl-paste` must not run per keystroke.
const CLIPBOARD_INGEST_INTERVAL: Duration = Duration::from_secs(2);

static LOGGED_CONTEXT_FAILURE: AtomicBool = AtomicBool::new(false);

pub struct KotohaEngine {
    dict: Arc<CompiledDict>,
    history_path: Option<PathBuf>,
    neural: Option<Arc<Mutex<LlamaEngine>>>,
}

pub struct KotohaSession {
    dict: Arc<CompiledDict>,
    neural: Option<Arc<Mutex<LlamaEngine>>>,
    context: Option<ContextManager>,
    live: LiveSession,
    app_program: String,
    surrounding_left: String,
    is_password: bool,
    script_override: Option<ScriptOverride>,
    neural_presentation: Option<NeuralPresentation>,
    last_clipboard_ingest: Option<Instant>,
}

/// The verifier's whole-composition preview, paired with the revision it was
/// produced for. kotoha-core keeps the preview beside the lattice segments
/// instead of inside them, so the presented view is rebuilt from it: the
/// preedit, the focused candidate list and the committed text then all show
/// the same surface.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NeuralPresentation {
    revision: u64,
    surface: String,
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

impl KotohaEngine {
    fn open(
        path: &Path,
        history_path: Option<PathBuf>,
        neural: Option<Arc<Mutex<LlamaEngine>>>,
    ) -> Result<Self, DictError> {
        Ok(Self {
            dict: Arc::new(CompiledDict::open(path)?),
            history_path,
            neural,
        })
    }
}

impl KotohaSession {
    fn new(engine: &KotohaEngine) -> Self {
        let mut context = open_context(engine.history_path.as_deref());
        if let Some(context) = context.as_mut() {
            context.set_clipboard_enabled(clipboard_enabled());
        }
        Self {
            dict: Arc::clone(&engine.dict),
            neural: engine.neural.clone(),
            context,
            live: LiveSession::new(),
            app_program: String::new(),
            surrounding_left: String::new(),
            is_password: false,
            script_override: None,
            neural_presentation: None,
            last_clipboard_ingest: None,
        }
    }

    fn reset_live(&mut self) {
        self.live = LiveSession::new();
        self.script_override = None;
        self.neural_presentation = None;
    }

    /// True when nothing about this focus may touch composition, history or
    /// clipboard: an explicit password field, a password manager window, or
    /// surrounding text that looks like a credential.
    fn is_sensitive(&self) -> bool {
        self.is_password
            || self
                .context
                .as_ref()
                .is_some_and(ContextManager::is_sensitive)
    }

    /// Reading the composition will hold once `extra` romaji arrives, so the
    /// snapshot describes the text the lattice is about to convert.
    fn predicted_reading(&self, extra: &str) -> String {
        let view = self.live.view();
        let mut reading = view.reading;
        if !view.pending_romaji.is_empty() || !extra.is_empty() {
            let mut romaji = view.pending_romaji;
            romaji.push_str(extra);
            reading.push_str(&romaji_to_hiragana(&romaji));
        }
        reading
    }

    fn snapshot_for(&mut self, reading: &str) -> ContextSnapshot {
        if self.is_password {
            return ContextSnapshot {
                is_sensitive: true,
                ..ContextSnapshot::default()
            };
        }
        let Some(context) = self.context.as_mut() else {
            return ContextSnapshot::default();
        };
        context.build_snapshot(reading).unwrap_or_else(|error| {
            warn_once(|| format!("context lookup failed ({error}); continuing without hints"));
            ContextSnapshot::default()
        })
    }

    /// Applies an edit through the dictionary merged with the context
    /// snapshot, and returns the snapshot so callers can reuse it.
    fn apply_edit(
        &mut self,
        reading: &str,
        operation: impl FnOnce(&mut LiveSession, &dyn Lexicon),
    ) -> ContextSnapshot {
        let snapshot = self.snapshot_for(reading);
        let dict = Arc::clone(&self.dict);
        let lexicon = ContextLexicon {
            dict: dict.as_ref(),
            snapshot: &snapshot,
        };
        operation(&mut self.live, &lexicon);
        snapshot
    }

    /// Runs the speculative verifier on an explicit conversion when a model is
    /// loaded and the focus is not sensitive.
    fn apply_neural(&mut self, snapshot: &ContextSnapshot) {
        let Some(neural) = self.neural.clone() else {
            return;
        };
        if snapshot.is_sensitive || self.is_sensitive() {
            return;
        }
        let view = self.live.view();
        if view.mode != SessionMode::Selecting || view.reading.is_empty() {
            return;
        }
        let dict = Arc::clone(&self.dict);
        let lexicon = ContextLexicon {
            dict: dict.as_ref(),
            snapshot,
        };
        let mut guard = match neural.lock() {
            Ok(guard) => guard,
            Err(_) => {
                warn_once(|| {
                    "neural engine lock is poisoned; keeping the lattice result".to_owned()
                });
                return;
            }
        };
        let mut converter =
            SpeculativeConverter::new(&mut guard, &lexicon, PromptFormat::default())
                .with_max_rounds(NEURAL_MAX_ROUNDS);
        match converter.convert(&view.reading, &snapshot.left_context) {
            Ok(conversion) => {
                if conversion.surface.trim().is_empty() {
                    warn_once(|| {
                        "neural conversion produced an empty surface; keeping the lattice result"
                            .to_owned()
                    });
                    return;
                }
                if !self.adopt_neural_surface(view.revision, conversion.surface) {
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

    /// Adopts the verifier's preview as the presented composition. The lattice
    /// itself is untouched, so the next candidate choice still comes from the
    /// exact ranks the user sees behind the preview.
    fn adopt_neural_surface(&mut self, revision: u64, surface: String) -> bool {
        if !self.live.apply_neural_result(revision, surface.clone()) {
            return false;
        }
        self.neural_presentation = Some(NeuralPresentation { revision, surface });
        true
    }

    /// Drops a neural preview on both layers. `next_candidate` is the only core
    /// operation that clears the override, so a forward/back pair restores the
    /// selected candidate while the presented lattice becomes authoritative.
    fn drop_neural_preview(&mut self) {
        if self.neural_presentation.take().is_none() {
            return;
        }
        self.live.next_candidate();
        self.live.prev_candidate();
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
        }
    }

    fn decorated_view(&self) -> SessionView {
        let mut view = self.live.view();
        if let Some(presentation) = self.active_presentation(view.revision) {
            apply_neural_presentation(&mut view, presentation);
        }
        if let Some(script) = self
            .script_override
            .filter(|script| script.revision == view.revision)
        {
            apply_script_override(&mut view, script);
        }
        view
    }

    /// The preview the user is looking at for this revision, if any. Anything
    /// that moves the composition advances the revision and retires it.
    fn active_presentation(&self, revision: u64) -> Option<&NeuralPresentation> {
        self.neural_presentation
            .as_ref()
            .filter(|presentation| presentation.revision == revision)
    }
}

/// The compiled dictionary merged with the runtime context tiers, so the
/// lattice sees domain vocabulary and learned history without a rebuild.
struct ContextLexicon<'a> {
    dict: &'a CompiledDict,
    snapshot: &'a ContextSnapshot,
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

fn env_trimmed(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn env_i32(key: &str, default: i32) -> i32 {
    env_trimmed(key)
        .and_then(|value| value.parse::<i32>().ok())
        .filter(|value| *value >= 0)
        .unwrap_or(default)
}

fn clipboard_enabled() -> bool {
    env_trimmed(CLIPBOARD_ENV)
        .is_some_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
}

fn resolve_history_path() -> Option<PathBuf> {
    resolve_history_path_from(|key| std::env::var(key).ok())
}

/// `KOTOHA_HISTORY_DB`, else `$XDG_DATA_HOME/kotoha/history.db`, else
/// `~/.local/share/kotoha/history.db`. `None` keeps the history in RAM.
fn resolve_history_path_from(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let trimmed = |value: Option<String>| {
        value
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    if let Some(explicit) = trimmed(lookup(HISTORY_DB_ENV)) {
        return (explicit != IN_MEMORY_HISTORY).then(|| PathBuf::from(explicit));
    }
    let data_home = trimmed(lookup("XDG_DATA_HOME"))
        .map(PathBuf::from)
        .or_else(|| trimmed(lookup("HOME")).map(|home| PathBuf::from(home).join(".local/share")))?;
    Some(data_home.join("kotoha").join("history.db"))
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

fn looks_like_gguf(path: &Path) -> bool {
    let mut magic = [0_u8; 4];
    match File::open(path) {
        Ok(mut file) => file.read_exact(&mut magic).is_ok() && &magic == b"GGUF",
        Err(_) => false,
    }
}

/// Loads the optional neural rescorer. Any failure is logged and degrades to
/// pure Rust-Mozc conversion.
fn load_neural() -> Option<Arc<Mutex<LlamaEngine>>> {
    let path = PathBuf::from(env_trimmed(MODEL_PATH_ENV)?);
    if !path.is_file() {
        warn(format_args!(
            "{MODEL_PATH_ENV}={} is not a file; continuing without the neural rescorer",
            path.display()
        ));
        return None;
    }
    if !looks_like_gguf(&path) {
        warn(format_args!(
            "{MODEL_PATH_ENV}={} is not a GGUF file; continuing without the neural rescorer",
            path.display()
        ));
        return None;
    }
    let mut config = LlamaEngineConfig::new(path.clone());
    config.n_gpu_layers = env_i32(NGL_ENV, 99);
    config.n_threads = env_i32(THREADS_ENV, 4).max(1);
    match LlamaEngine::new(config) {
        Ok(engine) => Some(Arc::new(Mutex::new(engine))),
        Err(error) => {
            warn(format_args!(
                "failed to load {} ({error}); continuing without the neural rescorer",
                path.display()
            ));
            None
        }
    }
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

fn apply_script_override(view: &mut SessionView, script: ScriptOverride) {
    if view.mode == SessionMode::Direct || view.reading.is_empty() {
        return;
    }
    for (index, segment) in view.segments.iter_mut().enumerate() {
        if script.scope == ScriptScope::Whole || index == view.focused_segment {
            segment.surface = script_surface(script.kind, segment);
        }
    }
    let mut display: String = view
        .segments
        .iter()
        .map(|segment| segment.surface.as_str())
        .collect();
    display.push_str(&view.pending_romaji);
    view.display_text = display;
}

/// Presents a whole-composition preview as one segment whose candidate 0 is the
/// preview itself. Displaying it this way is what keeps the preedit, the
/// candidate list and the commit text on exactly the same string.
fn apply_neural_presentation(view: &mut SessionView, presentation: &NeuralPresentation) {
    let surface = presentation.surface.clone();
    let mut candidates = Vec::with_capacity(view.candidates.len() + 1);
    candidates.push(surface.clone());
    candidates.extend(
        view.candidates
            .iter()
            .filter(|candidate| **candidate != surface)
            .cloned(),
    );
    let mut display = surface.clone();
    display.push_str(&view.pending_romaji);
    view.segments = vec![kotoha_core::Segment {
        start: 0,
        end: view.reading.len(),
        reading: view.reading.clone(),
        surface,
    }];
    view.focused_segment = 0;
    view.candidates = candidates;
    view.display_text = display;
}

fn candidate_index(view: &SessionView) -> Option<usize> {
    let segment = view.segments.get(view.focused_segment)?;
    view.candidates
        .iter()
        .position(|candidate| candidate == &segment.surface)
}

fn view_json(session: &KotohaSession, passthrough: bool) -> serde_json::Result<String> {
    let view = if passthrough {
        LiveSession::new().view()
    } else {
        session.decorated_view()
    };
    let mut value = serde_json::to_value(&view)?;
    if let Value::Object(object) = &mut value {
        object.insert("passthrough".to_owned(), Value::Bool(passthrough));
        object.insert(
            "composing".to_owned(),
            Value::Bool(view.mode != SessionMode::Direct),
        );
        object.insert(
            "is_password_field".to_owned(),
            Value::Bool(session.is_sensitive()),
        );
        object.insert(
            "candidate_index".to_owned(),
            candidate_index(&view).map_or(Value::Null, |index| Value::from(index as u64)),
        );
    }
    serde_json::to_string(&value)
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
        match KotohaEngine::open(Path::new(path), resolve_history_path(), load_neural()) {
            Ok(engine) => Box::into_raw(Box::new(engine)),
            Err(error) => {
                set_error(out_err, error.to_string());
                ptr::null_mut()
            }
        }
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
        session.app_program = c_string_lossy(app_program);
        session.surrounding_left = c_string_lossy(surrounding_left);
        session.is_password = is_password;
        let program = session.app_program.clone();
        let clipboard_due = session
            .last_clipboard_ingest
            .is_none_or(|last| last.elapsed() >= CLIPBOARD_INGEST_INTERVAL);
        if let Some(context) = session.context.as_mut() {
            context.set_focus(&program, None, Some(&session.surrounding_left), is_password);
            if clipboard_due && context.clipboard().enabled() && !context.is_sensitive() {
                context.ingest_clipboard(&WlPasteProvider, &program);
                session.last_clipboard_ingest = Some(Instant::now());
            }
        }
        if session.is_sensitive() {
            session.reset_live();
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
        if unsafe { &*session }.is_sensitive() {
            return passthrough_response(unsafe { &mut *session });
        }
        session_view_response(session, |session| {
            session.script_override = None;
            if ch.is_ascii_graphic() || ch == b' ' {
                let character = char::from(ch);
                let reading = session.predicted_reading(&character.to_string());
                session.apply_edit(&reading, |live, lexicon| {
                    live.push_ascii(character, lexicon);
                });
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_backspace(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            let reading = session.predicted_reading("");
            session.apply_edit(&reading, |live, lexicon| {
                live.backspace(lexicon);
            });
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_convert(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            let entering_selection = session.live.view().mode != SessionMode::Selecting;
            let reading = session.predicted_reading("");
            let snapshot = session.apply_edit(&reading, |live, lexicon| {
                live.convert(lexicon);
            });
            // Only the transition into selection previews the verifier: a later
            // Space press cycles the lattice candidates the user is looking at,
            // so re-running the verifier there would replace the candidate that
            // was just displayed.
            if entering_selection {
                session.apply_neural(&snapshot);
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_next_candidate(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            session.live.next_candidate();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_prev_candidate(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            session.live.prev_candidate();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_select_candidate(
    session: *mut KotohaSession,
    index: usize,
) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            let view = session.live.view();
            let count = view.candidates.len();
            if view.mode != SessionMode::Selecting || count == 0 {
                return;
            }
            // A live preview occupies presented slot 0 while the lattice ranks
            // stay untouched behind it, so the displayed index is shifted.
            let offset = if session.active_presentation(view.revision).is_some() {
                1
            } else {
                0
            };
            let Some(target) = index.checked_sub(offset).filter(|target| *target < count) else {
                return;
            };
            let current = candidate_index(&view).unwrap_or(0);
            let steps = (target + count - current) % count;
            for _ in 0..steps {
                session.live.next_candidate();
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_next_segment(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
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
            session.script_override = None;
            let reading = session.predicted_reading("");
            session.apply_edit(&reading, |live, lexicon| {
                live.resize_segment(delta_chars as isize, lexicon);
            });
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
            let view = session.live.view();
            if view.mode != SessionMode::Direct && !view.reading.is_empty() {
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
        let view = session.decorated_view();
        let pending = view.pending_romaji.clone();
        let active = view
            .display_text
            .strip_suffix(&pending)
            .unwrap_or(&view.display_text)
            .to_owned();
        let scripted = session
            .script_override
            .is_some_and(|script| script.revision == view.revision);
        let core_commit = session.live.commit();
        session.script_override = None;

        let mut text = active;
        text.push_str(&romaji_to_hiragana(&pending));
        let was_corrected = core_commit.was_corrected || text != core_commit.text;
        // F6-F10 transliterate the composition; the user is changing the script
        // of this commit, not teaching the lexicon that きょう is written キョウ.
        if !scripted {
            session.record_commit(&core_commit.reading, &text, was_corrected);
        }
        string_or_null(serde_json::to_string(&CommitResult {
            text,
            reading: core_commit.reading,
            was_corrected,
        }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_reset(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.reset_live();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_is_composing(session: *const KotohaSession) -> bool {
    guard_bool(|| {
        !session.is_null()
            && unsafe { &*session }.live.view().mode != SessionMode::Direct
            && !unsafe { &*session }.is_sensitive()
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
    use kotoha_context::{AppDomain, HistoryDb};
    use kotoha_dict::{InputEntry, compile_from_entries};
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
            InputEntry::new("あめ", "雨", 3, 3, 0),
            InputEntry::new("あめ", "飴", 3, 3, 100),
            InputEntry::new("いちがつついたち", "１月１日", 1, 1, 400),
            InputEntry::new("いちがつついたち", "1月1日", 1, 1, 900),
        ]
    }

    fn fixture_path() -> PathBuf {
        let entries = fixture_entries();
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

    fn engine_for(path: &Path, history_path: Option<PathBuf>) -> *mut KotohaEngine {
        let engine = KotohaEngine::open(path, history_path, None).expect("engine opens");
        Box::into_raw(Box::new(engine))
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

    unsafe fn take_json(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null());
        let string = unsafe { CString::from_raw(ptr) };
        serde_json::from_str(string.to_str().expect("utf8 json")).expect("valid json")
    }

    unsafe fn type_text(session: *mut KotohaSession, text: &str) -> Value {
        let mut view = Value::Null;
        for byte in text.bytes() {
            view = unsafe { take_json(kotoha_session_key_ascii(session, byte)) };
        }
        view
    }

    fn candidate_position(view: &Value, surface: &str) -> Option<usize> {
        view["candidates"]
            .as_array()?
            .iter()
            .position(|candidate| candidate.as_str() == Some(surface))
    }

    /// The current view without going through an operation that edits it.
    fn current_view(session: *mut KotohaSession) -> Value {
        let session = unsafe { &*session };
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
        assert_eq!(view["display_text"], "今日");
        assert_eq!(view["passthrough"], false);

        let selecting = unsafe { take_json(kotoha_session_convert(session)) };
        assert_eq!(selecting["mode"], "Selecting");
        assert_eq!(selecting["candidate_index"], 0);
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
        assert_eq!(preedit_text(&previewed), preview, "the preedit shows the preview");
        assert_eq!(previewed["segments"].as_array().expect("segments").len(), 1);
        assert_eq!(previewed["segments"][0]["surface"], preview);
        assert_eq!(previewed["candidates"][0], preview);
        assert_eq!(focused_candidate(&previewed), preview);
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
        let view = unsafe { take_json(kotoha_session_key_ascii(session, b'x')) };
        assert_eq!(view["passthrough"], true);
        assert_eq!(view["is_password_field"], true);
        assert_eq!(view["display_text"], "");
        assert_eq!(view["raw_ascii"], "");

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

        let session = session_for(engine);
        set_app(session, "code");
        let typed = unsafe { type_text(session, "ichigatsutsuitachi") };
        assert_eq!(
            typed["display_text"], "1月1日",
            "the learned surface is injected through ContextLexicon"
        );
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
        let lexicon = ContextLexicon {
            dict: &dict,
            snapshot: &snapshot,
        };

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
        assert_eq!(
            resolve_history_path_from(|key| match key {
                "XDG_DATA_HOME" => Some("/var/data".to_owned()),
                _ => None,
            }),
            Some(PathBuf::from("/var/data/kotoha/history.db"))
        );
        assert_eq!(
            resolve_history_path_from(|key| match key {
                "HOME" => Some("/home/tester".to_owned()),
                _ => None,
            }),
            Some(PathBuf::from("/home/tester/.local/share/kotoha/history.db"))
        );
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
        assert_eq!(view["display_text"], "今日");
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
}
