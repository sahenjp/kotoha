#![allow(clippy::missing_safety_doc)]

use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use kotoha_core::{
    CommitResult, Lexicon, LiveSession, SessionMode, SessionView, hira_to_kata, kata_to_hira,
    romaji_to_hiragana, to_fullwidth, to_halfwidth,
};
use kotoha_dict::CompiledDict;
use serde_json::Value;

pub struct KotohaEngine {
    dict: Arc<CompiledDict>,
}

pub struct KotohaSession {
    dict: Arc<CompiledDict>,
    live: LiveSession,
    app_program: String,
    surrounding_left: String,
    is_password: bool,
    script_override: Option<ScriptOverride>,
}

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

impl KotohaSession {
    fn new(dict: Arc<CompiledDict>) -> Self {
        Self {
            dict,
            live: LiveSession::new(),
            app_program: String::new(),
            surrounding_left: String::new(),
            is_password: false,
            script_override: None,
        }
    }

    fn lexicon(&self) -> DictLexicon {
        DictLexicon(Arc::clone(&self.dict))
    }

    fn reset_live(&mut self) {
        self.live = LiveSession::new();
        self.script_override = None;
    }

    fn decorated_view(&self) -> SessionView {
        let mut view = self.live.view();
        if let Some(script) = self
            .script_override
            .filter(|script| script.revision == view.revision)
        {
            apply_script_override(&mut view, script);
        }
        view
    }
}

struct DictLexicon(Arc<CompiledDict>);

impl Lexicon for DictLexicon {
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, kotoha_core::EntryRef<'a>),
    {
        self.0.for_each_prefix_match(reading, |len, entry| {
            f(
                len,
                kotoha_core::EntryRef {
                    surface: entry.surface,
                    lid: entry.lid,
                    rid: entry.rid,
                    cost: entry.cost,
                },
            );
        });
    }

    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        self.0.connection_cost(left_rid, right_lid)
    }

    fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.0.boundary_prefix_cost(lid)
    }

    fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.0.boundary_suffix_cost(rid)
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        self.0.is_segment_boundary(left_rid, right_lid)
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
            Value::Bool(session.is_password),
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

fn clear_script_and_edit(
    session: &mut KotohaSession,
    operation: impl FnOnce(&mut KotohaSession, &DictLexicon),
) {
    session.script_override = None;
    let lexicon = session.lexicon();
    operation(session, &lexicon);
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
        match CompiledDict::open(Path::new(path)) {
            Ok(dict) => Box::into_raw(Box::new(KotohaEngine {
                dict: Arc::new(dict),
            })),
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
        let dict = Arc::clone(&unsafe { &*engine }.dict);
        Box::into_raw(Box::new(KotohaSession::new(dict)))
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
        if is_password {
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
        if unsafe { &*session }.is_password {
            let session = unsafe { &mut *session };
            session.reset_live();
            return string_or_null(view_json(session, true));
        }
        session_view_response(session, |session| {
            if ch.is_ascii_graphic() || ch == b' ' {
                clear_script_and_edit(session, |session, lexicon| {
                    session.live.push_ascii(char::from(ch), lexicon);
                });
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_backspace(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            clear_script_and_edit(session, |session, lexicon| {
                session.live.backspace(lexicon);
            });
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_convert(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            clear_script_and_edit(session, |session, lexicon| {
                session.live.convert(lexicon);
            });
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
            if view.mode == SessionMode::Selecting && index < count && count > 0 {
                let current = candidate_index(&view).unwrap_or(0);
                let steps = (index + count - current) % count;
                for _ in 0..steps {
                    session.live.next_candidate();
                }
            }
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_next_segment(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
            session.live.next_segment();
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kotoha_session_prev_segment(session: *mut KotohaSession) -> *mut c_char {
    guard_ptr(|| {
        session_view_response(session, |session| {
            session.script_override = None;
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
            clear_script_and_edit(session, |session, lexicon| {
                session.live.resize_segment(delta_chars as isize, lexicon);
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
        let core_commit = session.live.commit();
        session.script_override = None;

        let mut text = active;
        text.push_str(&romaji_to_hiragana(&pending));
        let was_corrected = core_commit.was_corrected || text != core_commit.text;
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
            && !unsafe { &*session }.is_password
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
    use kotoha_dict::{InputEntry, compile_from_entries};
    use serde_json::Value;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    fn fixture_path() -> PathBuf {
        let entries = vec![
            InputEntry::new("きょう", "今日", 1, 1, 100),
            InputEntry::new("きょう", "京", 1, 1, 200),
            InputEntry::new("きょう", "教", 1, 1, 300),
            InputEntry::new("は", "は", 2, 2, 0),
            InputEntry::new("あめ", "雨", 3, 3, 0),
            InputEntry::new("あめ", "飴", 3, 3, 100),
        ];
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
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("kotoha-ffi-test-{}-{id}.kdict", std::process::id()));
        fs::write(&path, bytes).expect("fixture writes");
        path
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

    #[test]
    fn c_abi_roundtrip_conversion_selection_and_commit() {
        let path = fixture_path();
        let path_c = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let mut error = ptr::null_mut();
        let engine = unsafe { kotoha_engine_new(path_c.as_ptr(), &mut error) };
        assert!(!engine.is_null(), "error: {error:?}");
        assert_eq!(kotoha_abi_version(), 1);

        let session = unsafe { kotoha_session_new(engine) };
        assert!(!session.is_null());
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
            kotoha_session_free(ptr::null_mut());
            kotoha_engine_free(ptr::null_mut());
            kotoha_string_free(ptr::null_mut());
        }
    }

    #[test]
    fn password_field_passthrough_drops_composition() {
        let path = fixture_path();
        let path_c = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let engine = unsafe { kotoha_engine_new(path_c.as_ptr(), ptr::null_mut()) };
        let session = unsafe { kotoha_session_new(engine) };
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
        let path_c = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let engine = unsafe { kotoha_engine_new(path_c.as_ptr(), ptr::null_mut()) };
        let session = unsafe { kotoha_session_new(engine) };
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
        let path_c = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let engine = unsafe { kotoha_engine_new(path_c.as_ptr(), ptr::null_mut()) };

        for (kind, expected) in [(0, "きょう"), (1, "キョウ"), (2, "ｷｮｳ")] {
            let session = unsafe { kotoha_session_new(engine) };
            unsafe { type_text(session, "kyou") };
            let view = unsafe { take_json(kotoha_session_convert_script(session, kind)) };
            assert_eq!(view["display_text"], expected, "kind={kind}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected, "kind={kind}");
            unsafe { kotoha_session_free(session) };
        }

        for (kind, expected) in [(3, "ｈｅｌｌｏ"), (4, "hello")] {
            let session = unsafe { kotoha_session_new(engine) };
            unsafe { type_text(session, "hello") };
            let view = unsafe { take_json(kotoha_session_convert_script(session, kind)) };
            assert_eq!(view["display_text"], expected, "kind={kind}");
            let commit = unsafe { take_json(kotoha_session_commit(session)) };
            assert_eq!(commit["text"], expected, "kind={kind}");
            unsafe { kotoha_session_free(session) };
        }

        let session = unsafe { kotoha_session_new(engine) };
        unsafe { type_text(session, "kyou") };
        assert!(unsafe { kotoha_session_convert_script(session, 5) }.is_null());
        unsafe {
            kotoha_session_free(session);
            kotoha_engine_free(engine);
        }
        let _ = fs::remove_file(path);
    }
}
