//! C ABI described in `include/kotoha.h`.
//!
//! Every pointer argument must be null or come from this interface, and all
//! calls must happen on one thread.
#![allow(clippy::missing_safety_doc)]

use crate::{
    dict::Dict,
    learn::Memory,
    session::{Config, Engine, Key, Mods, Session, Style},
    worker::Worker,
};
use std::{
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    ptr,
    time::Duration,
};

#[repr(C)]
pub struct KtSpan {
    text: *const c_char,
    style: i32,
}

#[repr(C)]
pub struct KtCand {
    text: *const c_char,
    note: *const c_char,
}

#[repr(C)]
pub struct KtView {
    commit: *const c_char,
    delete_before: i32,
    caret: i32,
    spans: *const KtSpan,
    n_spans: i32,
    cands: *const KtCand,
    n_cands: i32,
    pick: i32,
    offset: i32,
    total: i32,
}

#[repr(C)]
pub struct KtConfig {
    live: bool,
    predict: bool,
    learn: bool,
    neural: bool,
    wide_space: bool,
    page: i32,
}

pub struct KtSession {
    s: Session,
    strings: Vec<CString>,
    spans: Vec<KtSpan>,
    cands: Vec<KtCand>,
    view: KtView,
}

impl KtSession {
    fn hold(&mut self, s: &str) -> *const c_char {
        let c = CString::new(s.replace('\0', "")).unwrap_or_default();
        self.strings.push(c);
        self.strings.last().unwrap().as_ptr()
    }
}

/// Keeps a panic from unwinding into the host.
fn guard<T>(fallback: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

unsafe fn text(p: *const c_char) -> Option<String> {
    // SAFETY: callers pass null or a NUL-terminated string.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_engine_new(
    dict: *const c_char,
    memory: *const c_char,
    program: *const c_char,
    model: *const c_char,
    gpu: bool,
) -> *mut Engine {
    let (dict, memory, program, model) = unsafe { (text(dict), text(memory), text(program), text(model)) };
    guard(ptr::null_mut(), || {
        let Some(path) = dict else { return ptr::null_mut() };
        let Ok(d) = Dict::open(path.as_ref()) else { return ptr::null_mut() };
        let command = match (program, model) {
            (Some(p), Some(m)) => vec![p, "brain".into(), path, m, if gpu { "gpu" } else { "cpu" }.into()],
            _ => vec![],
        };
        let mut worker = Worker::new(command.into_iter().map(PathBuf::from).collect());
        worker.start();
        let memory = Memory::open(memory.map(PathBuf::from));
        Box::into_raw(Box::new(Engine { dict: d, memory, worker, config: Config::default() }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_engine_free(e: *mut Engine) {
    if !e.is_null() {
        guard((), || drop(unsafe { Box::from_raw(e) }));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_engine_config(e: *mut Engine, c: *const KtConfig) {
    let (Some(e), Some(c)) = (unsafe { e.as_mut() }, unsafe { c.as_ref() }) else { return };
    e.config = Config {
        live: c.live,
        predict: c.predict,
        learn: c.learn,
        neural: c.neural,
        page: c.page.clamp(1, 9) as usize,
        wide_space: c.wide_space,
    };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_engine_event(e: *const Engine) -> isize {
    unsafe { e.as_ref() }.map_or(-1, |e| e.worker.event())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_engine_drain(e: *mut Engine) {
    if let Some(e) = unsafe { e.as_ref() } {
        e.worker.drain_event();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn kt_session_new() -> *mut KtSession {
    let view = KtView {
        commit: ptr::null(),
        delete_before: 0,
        caret: 0,
        spans: ptr::null(),
        n_spans: 0,
        cands: ptr::null(),
        n_cands: 0,
        pick: 0,
        offset: 0,
        total: 0,
    };
    Box::into_raw(Box::new(KtSession { s: Session::default(), strings: vec![], spans: vec![], cands: vec![], view }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_free(s: *mut KtSession) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// Runs `f` on a live pair and drops the composition if it panics.
unsafe fn with<T>(e: *mut Engine, s: *mut KtSession, fallback: T, f: impl FnOnce(&mut Engine, &mut Session) -> T) -> T {
    let (Some(e), Some(s)) = (unsafe { e.as_mut() }, unsafe { s.as_mut() }) else { return fallback };
    match catch_unwind(AssertUnwindSafe(|| f(e, &mut s.s))) {
        Ok(v) => v,
        Err(_) => {
            let private = s.s.private;
            s.s = Session::default();
            s.s.private = private;
            fallback
        }
    }
}

fn keysym(sym: u32) -> Option<Key> {
    Some(match sym {
        0x20 | 0xff80 => Key::Space,
        0x21..=0x7e => Key::Char(sym as u8 as char),
        0xa5 => Key::Char('\\'),
        0xffaa..=0xffb9 => Key::Char((sym - 0xff80) as u8 as char),
        0xff08 => Key::Backspace,
        0xff09 | 0xfe20 => Key::Tab,
        0xff0d | 0xff8d => Key::Enter,
        0xff1b => Key::Escape,
        0xff22 => Key::Muhenkan,
        0xff23 => Key::Henkan,
        0xff50 | 0xff95 => Key::Home,
        0xff51 | 0xff96 => Key::Left,
        0xff52 | 0xff97 => Key::Up,
        0xff53 | 0xff98 => Key::Right,
        0xff54 | 0xff99 => Key::Down,
        0xff55 | 0xff9a => Key::PageUp,
        0xff56 | 0xff9b => Key::PageDown,
        0xff57 | 0xff9c => Key::End,
        0xffff | 0xff9f => Key::Delete,
        0xffbe..=0xffc9 => Key::F((sym - 0xffbd) as u8),
        _ => return None,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_key(e: *mut Engine, s: *mut KtSession, sym: u32, state: u32) -> bool {
    let mods = Mods { shift: state & 1 != 0, ctrl: state & 4 != 0, other: state & (8 | 64) != 0 };
    // Unknown keys stay with the composition instead of moving the app's cursor.
    let f = |e: &mut Engine, s: &mut Session| match keysym(sym) {
        Some(k) => s.key(e, k, mods),
        None => s.active(),
    };
    unsafe { with(e, s, false, f) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_pick(e: *mut Engine, s: *mut KtSession, row: i32) {
    if (0..9).contains(&row) {
        let key = Key::Char((b'1' + row as u8) as char);
        let f = |e: &mut Engine, s: &mut Session| {
            if s.suggesting() {
                s.take_offer(e, row as usize);
            } else if s.listing() {
                s.key(e, key, Mods::default());
            }
        };
        unsafe { with(e, s, (), f) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_poll(e: *mut Engine, s: *mut KtSession) -> bool {
    unsafe { with(e, s, false, |e, s| s.poll(e, Duration::ZERO)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_wait(s: *const KtSession) -> i32 {
    unsafe { s.as_ref() }.and_then(|s| s.s.wait()).map_or(0, |d| d.as_millis() as i32)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_tick(e: *mut Engine, s: *mut KtSession) -> bool {
    unsafe { with(e, s, false, |e, s| s.tick(e)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_release(e: *mut Engine, s: *mut KtSession) -> bool {
    unsafe { with(e, s, false, |e, s| s.release(e)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_flush(e: *mut Engine, s: *mut KtSession) {
    unsafe { with(e, s, (), |e, s| s.flush(e)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_reset(s: *mut KtSession) {
    if let Some(s) = unsafe { s.as_mut() } {
        s.s.reset();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_active(s: *const KtSession) -> bool {
    unsafe { s.as_ref() }.is_some_and(|s| s.s.active())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_context(s: *mut KtSession, before: *const c_char) {
    let before = unsafe { text(before) };
    if let Some(s) = unsafe { s.as_mut() } {
        match before {
            Some(t) => s.s.set_context(&t),
            None => s.s.forget_context(),
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_private(s: *mut KtSession, on: bool) {
    if let Some(s) = unsafe { s.as_mut() } {
        s.s.private = on;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn kt_session_view(e: *mut Engine, s: *mut KtSession) -> *const KtView {
    let (Some(e), Some(s)) = (unsafe { e.as_ref() }, unsafe { s.as_mut() }) else { return ptr::null() };
    let v = guard(Default::default(), || s.s.view(e));
    s.strings.clear();
    s.spans.clear();
    s.cands.clear();
    let whole: String = v.spans.iter().map(|x| x.0.as_str()).collect();
    let caret = whole.char_indices().nth(v.caret).map_or(whole.len(), |x| x.0);
    for (t, style) in &v.spans {
        let text = s.hold(t);
        let style = match style {
            Style::Plain => 0,
            Style::Focus => 1,
            Style::Pending => 2,
        };
        s.spans.push(KtSpan { text, style });
    }
    for (t, n) in &v.cands {
        let (text, note) = (s.hold(t), s.hold(n));
        s.cands.push(KtCand { text, note });
    }
    let commit = s.hold(&v.commit);
    s.view = KtView {
        commit,
        delete_before: v.delete as i32,
        caret: caret as i32,
        spans: s.spans.as_ptr(),
        n_spans: s.spans.len() as i32,
        cands: s.cands.as_ptr(),
        n_cands: s.cands.len() as i32,
        pick: v.pick.map_or(-1, |p| p as i32),
        offset: v.offset as i32,
        total: v.total as i32,
    };
    &s.view
}
