//! Shared implementation for the native Kotoha settings utility.

use std::path::{Path, PathBuf};
use std::time::Instant;

use kotoha_config::{KotohaConfig, ai_models_cache_path, env_lookup};
use kotoha_context::{
    ContextManager, ContextSnapshot, ModelAliasRegistry, ModelAliasSnapshot, SpecialDictOptions,
    UserDict,
};
use kotoha_core::{
    LiveSession, MemoryLexicon, RomajiOptions, SessionOptions, SessionView, kata_to_hira,
    romaji_to_hiragana_with_options,
};
use kotoha_dict::CompiledDict;

/// Parsed command-line options. The GUI starts only when `check` is false.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOptions {
    pub config: Option<PathBuf>,
    pub check: bool,
    pub help: bool,
}

impl CliOptions {
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            config: None,
            check: false,
            help: false,
        };
        let mut args: Vec<String> = args.into_iter().collect();
        if args.first().is_some_and(|first| !first.starts_with('-')) {
            args.remove(0);
        }
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--check" => options.check = true,
                "-h" | "--help" => options.help = true,
                "--config" => {
                    let value = args
                        .next()
                        .ok_or_else(|| "--config requires a path".to_owned())?;
                    options.config = Some(PathBuf::from(value));
                }
                _ if arg.starts_with("--config=") => {
                    let value = arg.trim_start_matches("--config=");
                    if value.is_empty() {
                        return Err("--config requires a path".to_owned());
                    }
                    options.config = Some(PathBuf::from(value));
                }
                _ => return Err(format!("unknown argument: {arg}")),
            }
        }
        Ok(options)
    }
}

pub fn usage() -> &'static str {
    "こと葉 設定 (kotoha-settings)\n\nUSAGE:\n    kotoha-settings [--config <PATH>] [--check]\n\nOPTIONS:\n    --config <PATH>  Use an explicit config.json path\n    --check          Load assets, run a sandbox sanity check, print JSON, and exit\n    -h, --help       Print this help"
}

/// A compiled-dictionary adapter for the conversion-core lexicon trait.
pub struct DictLexicon<'a>(pub &'a CompiledDict);

impl kotoha_core::Lexicon for DictLexicon<'_> {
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

/// A small in-memory lexicon keeps the sandbox useful on a fresh machine with
/// no compiled dictionary. It is deliberately tiny; real conversion comes from
/// the configured `.kdict` whenever one exists.
pub fn fallback_lexicon() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface, cost) in [
        ("きょう", "今日", 80),
        ("きょう", "京", 180),
        ("は", "は", 20),
        ("いい", "いい", 80),
        ("てんき", "天気", 100),
        ("です", "です", 30),
        ("なんば", "難波", 100),
        ("で", "で", 20),
        ("を", "を", 20),
        ("つかう", "使う", 100),
    ] {
        lexicon.insert(reading, surface, 0, 0, cost);
    }
    lexicon
}

pub fn session_options(config: &KotohaConfig) -> SessionOptions {
    SessionOptions {
        romaji: RomajiOptions {
            numeric_punctuation: config.romaji_numeric_punctuation,
            www_literal: config.romaji_www_literal,
            mb_mp_n: config.romaji_mb_mp_n,
            auto_english_mix: config.auto_english_mix,
        },
        hiragana_backspace: config.hiragana_backspace,
        enable_kototok_segmentation: config.enable_kototok_segmentation,
        enable_typo_correction: config.enable_typo_correction,
        enable_embedding_prediction: config.enable_embedding_prediction,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxResult {
    pub raw_ascii: String,
    pub reading: String,
    pub pending_romaji: String,
    pub display_text: String,
    pub segments: Vec<(String, String)>,
    pub candidates: Vec<String>,
    pub latency_us: u128,
}

struct SandboxLexicon<'a, L: kotoha_core::Lexicon> {
    base: &'a L,
    snapshot: &'a ContextSnapshot,
}

impl<L: kotoha_core::Lexicon> kotoha_core::Lexicon for SandboxLexicon<'_, L> {
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, kotoha_core::EntryRef<'a>),
    {
        let boosts = &self.snapshot.history_boosts;
        self.base.for_each_prefix_match(reading, |len, entry| {
            let cost = if boosts.is_empty() {
                entry.cost
            } else {
                let slice = &reading[..len];
                let delta = boosts
                    .get(&(slice.to_owned(), entry.surface.to_owned()))
                    .copied()
                    .or_else(|| {
                        let hira = kata_to_hira(slice);
                        boosts.get(&(hira, entry.surface.to_owned())).copied()
                    });
                match delta {
                    Some(delta) => i16::try_from(
                        (i32::from(entry.cost) + delta)
                            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)),
                    )
                    .unwrap_or(entry.cost),
                    None => entry.cost,
                }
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
        self.base.connection_cost(left_rid, right_lid)
    }

    fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.base.boundary_prefix_cost(lid)
    }

    fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.base.boundary_suffix_cost(rid)
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        self.base.is_segment_boundary(left_rid, right_lid)
    }
}

fn sandbox_result_from_view(
    view: SessionView,
    max_candidates: usize,
    latency_us: u128,
) -> SandboxResult {
    SandboxResult {
        raw_ascii: view.raw_ascii,
        reading: view.reading,
        pending_romaji: view.pending_romaji,
        display_text: view.display_text,
        segments: view
            .segments
            .into_iter()
            .map(|segment| (segment.reading, segment.surface))
            .collect(),
        candidates: view.candidates.into_iter().take(max_candidates).collect(),
        latency_us,
    }
}

fn evaluate_with_lexicon(
    input: &str,
    config: &KotohaConfig,
    lexicon: &dyn kotoha_core::Lexicon,
) -> SandboxResult {
    let started = Instant::now();
    let mut session = LiveSession::with_options(session_options(config));
    let mut view: SessionView = session.view();
    for ch in input.chars() {
        view = if ch.is_ascii() {
            session.push_ascii(ch, lexicon)
        } else {
            session.push_kana(&ch.to_string(), lexicon)
        };
    }
    let latency_us = started.elapsed().as_micros();
    sandbox_result_from_view(view, config.max_candidates, latency_us)
}

/// Evaluates romaji in the exact same live session implementation used by the
/// IME frontends. A compiled dictionary is used when available; otherwise the
/// tiny fallback lexicon supplies a deterministic sanity-check result.
pub fn evaluate_sandbox(
    input: &str,
    config: &KotohaConfig,
    dict: Option<&CompiledDict>,
) -> SandboxResult {
    if let Some(dict) = dict {
        evaluate_with_lexicon(input, config, &DictLexicon(dict))
    } else {
        evaluate_with_lexicon(input, config, &fallback_lexicon())
    }
}

/// Evaluates sandbox input with full `ContextManager` integration (user dict,
/// special dicts, convenience conversions, AI model aliases, and history).
pub fn evaluate_sandbox_with_context(
    input: &str,
    config: &KotohaConfig,
    dict: Option<&CompiledDict>,
    context: &mut ContextManager,
) -> SandboxResult {
    sync_context_options(context, config);
    if let Some(dict) = dict {
        evaluate_sandbox_with_base(input, config, &DictLexicon(dict), context)
    } else {
        evaluate_sandbox_with_base(input, config, &fallback_lexicon(), context)
    }
}

fn evaluate_sandbox_with_base<L: kotoha_core::Lexicon>(
    input: &str,
    config: &KotohaConfig,
    base: &L,
    context: &mut ContextManager,
) -> SandboxResult {
    let options = session_options(config);
    let started = Instant::now();
    let trimmed = input.trim();
    if trimmed.is_ascii() && !trimmed.is_empty() {
        let raw_snapshot = context.build_snapshot(trimmed).unwrap_or_default();
        if raw_snapshot
            .dynamic_entries
            .iter()
            .any(|entry| entry.reading.eq_ignore_ascii_case(trimmed))
        {
            let lexicon = SandboxLexicon {
                base,
                snapshot: &raw_snapshot,
            };
            let mut session = LiveSession::with_options(options);
            let view = session.push_kana(trimmed, &lexicon);
            let latency_us = started.elapsed().as_micros();
            return sandbox_result_from_view(view, config.max_candidates, latency_us);
        }
    }

    let reading = romaji_to_hiragana_with_options(input, options.romaji);
    let snapshot = context.build_snapshot(&reading).unwrap_or_default();
    let lexicon = SandboxLexicon {
        base,
        snapshot: &snapshot,
    };
    let mut session = LiveSession::with_options(options);
    let mut view = session.view();
    for ch in input.chars() {
        view = if ch.is_ascii() {
            session.push_ascii(ch, &lexicon)
        } else {
            session.push_kana(&ch.to_string(), &lexicon)
        };
    }
    let latency_us = started.elapsed().as_micros();
    sandbox_result_from_view(view, config.max_candidates, latency_us)
}

pub fn sync_context_options(context: &mut ContextManager, config: &KotohaConfig) {
    context.set_special_dict_options(SpecialDictOptions {
        seiyuu_aliases: config.enable_seiyuu_aliases,
        slang_conversions: config.enable_slang_conversions,
        otaku_correction: config.enable_otaku_correction,
    });
    context.set_convenience_conversions_enabled(config.enable_convenience_conversions);
    context.set_datetime_candidates_enabled(config.enable_datetime_candidates);
    context.set_history_enabled(config.enable_history);
    context.set_auto_learning_enabled(config.enable_auto_learning);
}

pub fn resolve_user_dict_path(config: &KotohaConfig, config_path: &Path) -> Option<PathBuf> {
    config
        .user_dict_path
        .as_ref()
        .filter(|path| !path.as_os_str().is_empty())
        .map(|path| kotoha_config::expand_tilde_with(path, env_lookup))
        .or_else(|| {
            let parent = config_path.parent().filter(|p| !p.as_os_str().is_empty());
            if parent.is_some() || config_path.file_name().is_some() {
                Some(config_path.with_file_name("user_dict.json"))
            } else {
                config.user_dict_path(env_lookup)
            }
        })
}

pub fn resolve_history_path(config: &KotohaConfig) -> Option<PathBuf> {
    config.history_path(env_lookup)
}

pub fn resolve_ai_models_cache_path() -> PathBuf {
    ai_models_cache_path(env_lookup).unwrap_or_else(|| {
        std::env::temp_dir()
            .join("kotoha")
            .join("latest_models.json")
    })
}

pub fn load_user_dict_for(
    config: &KotohaConfig,
    config_path: &Path,
) -> (UserDict, Option<PathBuf>, Option<String>) {
    let Some(path) = resolve_user_dict_path(config, config_path) else {
        return (UserDict::default(), None, None);
    };
    match UserDict::load(&path) {
        Ok(dict) => (dict, Some(path), None),
        Err(error) => (UserDict::default(), Some(path), Some(error.to_string())),
    }
}

pub fn load_model_alias_state(cache_path: &Path) -> (ModelAliasRegistry, u64) {
    let fetched_at_unix = std::fs::read(cache_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<ModelAliasSnapshot>(&bytes).ok())
        .map_or(0, |snapshot| snapshot.fetched_at_unix);
    let registry = if cache_path.is_file() {
        ModelAliasRegistry::load(cache_path)
    } else {
        ModelAliasRegistry::default()
    };
    (registry, fetched_at_unix)
}

pub const MODEL_ALIAS_FAMILIES: &[(&str, &str)] = &[
    ("sol", "そる"),
    ("astra", "あすとら"),
    ("terra", "てら"),
    ("luna", "るな"),
    ("gpt", "chatgpt / じーぴーてぃー"),
    ("opus", "おぱす"),
    ("sonnet", "そねっと"),
    ("haiku", "はいく"),
    ("fable", "ふぇいぶる"),
    ("claude", "くろーど"),
    ("hydrogen", "はいどろじぇん"),
    ("neon", "ねおん"),
    ("carbon", "かーぼん"),
    ("gemini", "じぇみに"),
    ("glm", "じーえるえむ"),
    ("deepseek", "でぃーぷしーく"),
    ("grok", "ぐろっく"),
];

/// Formats a Unix epoch timestamp in JST (`YYYY/MM/DD HH:MM:SS JST`).
pub fn format_unix_jst(epoch_secs: u64) -> String {
    if epoch_secs == 0 {
        return "内蔵カタログ（未取得）".to_owned();
    }
    let jst = epoch_secs.saturating_add(9 * 3600);
    let days = (jst / 86_400) as i64;
    let secs_of_day = jst % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}/{month:02}/{day:02} {hour:02}:{minute:02}:{second:02} JST")
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

pub fn resolve_config_path(explicit: Option<&Path>) -> Option<PathBuf> {
    explicit
        .map(Path::to_path_buf)
        .or_else(kotoha_config::config_path)
}

/// Loads the selected configuration while preserving parse errors for interactive
/// callers. The returned configuration is a safe defaults-plus-environment copy
/// when the file is corrupt; `error` tells the caller not to save over it.
pub fn try_load_config(
    explicit: Option<&Path>,
) -> (KotohaConfig, Option<PathBuf>, bool, Option<String>) {
    let path = resolve_config_path(explicit);
    let Some(path) = path else {
        return (KotohaConfig::load(), None, false, None);
    };
    match KotohaConfig::try_load_from_path(&path) {
        Ok(Some(config)) => (config, Some(path), true, None),
        Ok(None) => (KotohaConfig::load_from_path(&path), Some(path), false, None),
        Err(error) => (
            KotohaConfig::load_from_path(&path),
            Some(path.clone()),
            path.is_file(),
            Some(error),
        ),
    }
}

pub fn load_config(explicit: Option<&Path>) -> (KotohaConfig, Option<PathBuf>, bool) {
    let (config, path, existed, _) = try_load_config(explicit);
    (config, path, existed)
}

/// Loads the raw configuration file for interactive editing without baking
/// transient `KOTOHA_*` environment overrides into saved state.
pub fn try_load_config_file(
    explicit: Option<&Path>,
) -> (KotohaConfig, Option<PathBuf>, bool, Option<String>) {
    let path = resolve_config_path(explicit);
    let Some(path) = path else {
        return (KotohaConfig::default(), None, false, None);
    };
    match KotohaConfig::try_load_file_from_path(&path) {
        Ok(Some(config)) => (config, Some(path), true, None),
        Ok(None) => (KotohaConfig::default(), Some(path), false, None),
        Err(error) => (
            KotohaConfig::default(),
            Some(path.clone()),
            path.is_file(),
            Some(error),
        ),
    }
}

/// Parses Linux dark-theme hints from `gsettings` output and `GTK_THEME`.
pub fn parse_system_dark_hint(
    gsettings_stdout: Option<&str>,
    gtk_theme: Option<&str>,
) -> Option<bool> {
    if let Some(output) = gsettings_stdout {
        let normalized = output.trim().trim_matches('\'').to_ascii_lowercase();
        if normalized.contains("prefer-dark") {
            return Some(true);
        }
        if normalized.contains("prefer-light") {
            return Some(false);
        }
    }
    if let Some(theme) = gtk_theme {
        let normalized = theme.trim().to_ascii_lowercase();
        if !normalized.is_empty() {
            return Some(normalized.contains("dark"));
        }
    }
    None
}

/// Probes the desktop dark-mode preference on Linux when winit reports `None`.
pub fn detect_system_dark_fallback() -> Option<bool> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let gsettings = std::process::Command::new("gsettings")
        .args(["get", "org.gnome.desktop.interface", "color-scheme"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok());
    let gtk_theme = std::env::var("GTK_THEME").ok();
    parse_system_dark_hint(gsettings.as_deref(), gtk_theme.as_deref())
}

/// Returns whether user dictionary mutations may be persisted to disk.
pub fn can_save_user_dict(has_path: bool, load_failed: bool) -> bool {
    has_path && !load_failed
}

/// Recursively discovers files with an extension, bounded so model folders do
/// not make startup expensive. Symlinked files are followed, but symlinked
/// directories are skipped to prevent loops.
pub fn discover_files_with_ext(
    roots: &[PathBuf],
    extension: &str,
    max_depth: usize,
    max_files: usize,
) -> Vec<PathBuf> {
    fn visit(
        dir: &Path,
        extension: &str,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<PathBuf>,
        max_files: usize,
    ) {
        if out.len() >= max_files {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if out.len() >= max_files {
                break;
            }
            let path = entry.path();
            let name = entry.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() && depth < max_depth {
                visit(&path, extension, depth + 1, max_depth, out, max_files);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
                && (file_type.is_file()
                    || (file_type.is_symlink()
                        && std::fs::metadata(&path).is_ok_and(|meta| meta.is_file())))
            {
                out.push(path);
            }
        }
    }

    let mut out = Vec::new();
    for root in roots {
        visit(root, extension, 0, max_depth, &mut out, max_files);
        if out.len() >= max_files {
            break;
        }
    }
    out.sort();
    out.dedup();
    out
}

fn non_empty_env(lookup: &impl Fn(&str) -> Option<String>, key: &str) -> Option<PathBuf> {
    lookup(key)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn push_unique_dir(roots: &mut Vec<PathBuf>, path: PathBuf) {
    if !roots.contains(&path) {
        roots.push(path);
    }
}

pub fn model_search_roots_with(lookup: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let mut base_dirs = Vec::new();
    let home = non_empty_env(&lookup, "HOME").or_else(|| non_empty_env(&lookup, "USERPROFILE"));
    if cfg!(windows) {
        if let Some(local) = non_empty_env(&lookup, "LOCALAPPDATA") {
            push_unique_dir(&mut base_dirs, local.join("kotoha"));
        }
        if let Some(app_data) = non_empty_env(&lookup, "APPDATA") {
            push_unique_dir(&mut base_dirs, app_data.join("kotoha"));
        }
        let program_data = non_empty_env(&lookup, "PROGRAMDATA")
            .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"));
        push_unique_dir(&mut base_dirs, program_data.join("kotoha"));
    } else if cfg!(target_os = "macos") {
        if let Some(home) = &home {
            push_unique_dir(&mut base_dirs, home.join("Library/Application Support/kotoha"));
            push_unique_dir(&mut base_dirs, home.join("Library/Caches/kotoha"));
        }
        push_unique_dir(&mut base_dirs, PathBuf::from("/Library/Application Support/kotoha"));
        push_unique_dir(&mut base_dirs, PathBuf::from("/usr/local/share/kotoha"));
    } else {
        if let Some(data) = non_empty_env(&lookup, "XDG_DATA_HOME") {
            push_unique_dir(&mut base_dirs, data.join("kotoha"));
        }
        if let Some(cache) = non_empty_env(&lookup, "XDG_CACHE_HOME") {
            push_unique_dir(&mut base_dirs, cache.join("kotoha"));
        }
        if let Some(home) = &home {
            push_unique_dir(&mut base_dirs, home.join(".local/share/kotoha"));
            push_unique_dir(&mut base_dirs, home.join(".cache/kotoha"));
        }
        push_unique_dir(&mut base_dirs, PathBuf::from("/usr/share/kotoha"));
        push_unique_dir(&mut base_dirs, PathBuf::from("/usr/local/share/kotoha"));
        push_unique_dir(&mut base_dirs, PathBuf::from("/opt/kotoha"));
    }
    let mut roots = Vec::new();
    for dir in base_dirs {
        push_unique_dir(&mut roots, dir.join("models"));
        push_unique_dir(&mut roots, dir);
    }
    if let Some(home) = home {
        push_unique_dir(&mut roots, home.join("models"));
        if cfg!(windows) || !cfg!(target_os = "macos") {
            push_unique_dir(&mut roots, home.join("Models"));
        }
    }
    roots
}

pub fn model_search_roots() -> Vec<PathBuf> {
    model_search_roots_with(env_lookup)
}

pub fn dict_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(data) = kotoha_config::data_dir() {
        push_unique_dir(&mut roots, data);
    }
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            push_unique_dir(&mut roots, PathBuf::from(local).join("kotoha"));
        }
        push_unique_dir(&mut roots, PathBuf::from(r"C:\ProgramData\kotoha"));
    } else if cfg!(target_os = "macos") {
        push_unique_dir(&mut roots, PathBuf::from("/Library/Application Support/kotoha"));
        push_unique_dir(&mut roots, PathBuf::from("/usr/local/share/kotoha"));
    } else {
        push_unique_dir(&mut roots, PathBuf::from("/usr/share/kotoha"));
        push_unique_dir(&mut roots, PathBuf::from("/usr/local/share/kotoha"));
    }
    roots
}

pub fn font_candidates() -> Vec<PathBuf> {
    if cfg!(windows) {
        [
            r"C:\Windows\Fonts\YuGothM.ttc",
            r"C:\Windows\Fonts\YuGothR.ttc",
            r"C:\Windows\Fonts\meiryo.ttc",
            r"C:\Windows\Fonts\msgothic.ttc",
        ]
        .iter()
        .map(PathBuf::from)
        .collect()
    } else if cfg!(target_os = "macos") {
        [
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
        .iter()
        .map(PathBuf::from)
        .collect()
    } else {
        [
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto/NotoSansJP-Regular.otf",
            "/usr/share/fonts/TTF/BIZUDGothic-Regular.ttf",
            "/usr/share/fonts/IPA/ipag.ttf",
        ]
        .iter()
        .map(PathBuf::from)
        .collect()
    }
}

pub fn first_existing_font() -> Option<PathBuf> {
    font_candidates().into_iter().find(|path| path.is_file())
}

fn configured_dict_candidates(config: &KotohaConfig) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path) = &config.dict_path {
        candidates.push(kotoha_config::expand_tilde_with(path, env_lookup));
    } else {
        candidates.extend(config.dict_candidates());
        candidates.extend(discover_files_with_ext(&dict_search_roots(), "kdict", 1, 8));
    }
    candidates
}

/// Best-effort dictionary path used to key the sandbox cache. Existing files
/// win; otherwise the first candidate gives deletion a stable key.
pub fn configured_dict_path(config: &KotohaConfig) -> Option<PathBuf> {
    let candidates = configured_dict_candidates(config);
    candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
        .or_else(|| candidates.into_iter().next())
}

pub fn open_configured_dict(config: &KotohaConfig) -> Option<(PathBuf, CompiledDict)> {
    configured_dict_candidates(config)
        .into_iter()
        .find_map(|path| {
            CompiledDict::open(&path)
                .ok()
                .map(|dict| (path.clone(), dict))
        })
}

pub fn discovered_models() -> Vec<PathBuf> {
    let mut models = discover_files_with_ext(&model_search_roots(), "gguf", 3, 24);
    models.sort_by_key(
        |path| match path.file_name().and_then(|name| name.to_str()) {
            Some("kotoha-ultra-90m-v1-Q8_0.gguf") => 0,
            Some("kotoha-ultra-90m-v1-Q4_K_M.gguf") => 1,
            Some("kotoha-ultra-310m-v1-s3-Q8_0.gguf") => 2,
            Some("kotoha-standard.gguf") => 3,
            Some("kotoha-lite.gguf") => 4,
            _ => 5,
        },
    );
    models
}

pub fn discovered_dicts() -> Vec<PathBuf> {
    discover_files_with_ext(&dict_search_roots(), "kdict", 2, 12)
}

pub fn check_json(config_path: Option<PathBuf>) -> String {
    let path_ref = config_path.as_deref();
    let (config, resolved, existed, load_error) = try_load_config(path_ref);
    let font = first_existing_font();
    let dict = open_configured_dict(&config);
    let models = discovered_models();
    let result = evaluate_sandbox(
        "kyouhaiitenkidesu",
        &config,
        dict.as_ref().map(|(_, dict)| dict),
    );
    serde_json::json!({
        "config_path": resolved.as_ref().map(|path| path.display().to_string()),
        "config_exists": existed,
        "config_error": load_error,
        "font": font.as_ref().map(|path| path.display().to_string()),
        "dictionary": dict.as_ref().map(|(path, _)| path.display().to_string()),
        "models": models.iter().map(|path| path.display().to_string()).collect::<Vec<_>>(),
        "sandbox": {
            "reading": result.reading,
            "display_text": result.display_text,
            "latency_us": result.latency_us,
            "segments": result.segments.iter().map(|(reading, surface)| serde_json::json!({"reading": reading, "surface": surface})).collect::<Vec<_>>(),
            "candidates": result.candidates,
        }
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kotoha_config::KotohaConfig;

    #[test]
    fn cli_args_parse_check_config_and_help() {
        let parsed = CliOptions::parse(vec![
            "kotoha-settings".into(),
            "--config".into(),
            "/tmp/kotoha.json".into(),
            "--check".into(),
        ])
        .expect("valid arguments");
        assert!(parsed.check);
        assert_eq!(parsed.config, Some(PathBuf::from("/tmp/kotoha.json")));
        assert!(!parsed.help);

        let help =
            CliOptions::parse(vec!["kotoha-settings".into(), "--help".into()]).expect("valid help");
        assert!(help.help);
        assert!(CliOptions::parse(vec!["kotoha-settings".into(), "--bad".into()]).is_err());
        assert!(CliOptions::parse(vec!["kotoha-settings".into(), "--config".into()]).is_err());
        assert!(
            CliOptions::parse(vec!["--check".into()])
                .expect("flag-only parse")
                .check
        );
    }

    #[test]
    fn config_save_reload_and_dirty_tracking_roundtrip() {
        let root = std::env::temp_dir().join(format!(
            "kotoha-settings-test-{}-{}",
            std::process::id(),
            "roundtrip"
        ));
        let path = root.join("config.json");
        let mut config = KotohaConfig::default();
        let saved = config.clone();
        assert_eq!(config, saved);
        config.max_candidates = 7;
        config.romaji_www_literal = false;
        assert_ne!(config, saved);
        config.save_to(&path).expect("save config");
        let loaded = KotohaConfig::load_from_path(&path);
        assert_eq!(loaded.max_candidates, 7);
        assert!(!loaded.romaji_www_literal);
        config = loaded.clone();
        assert_eq!(config, loaded);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn try_load_config_reports_corrupt_json_without_erasing_it() {
        let root =
            std::env::temp_dir().join(format!("kotoha-settings-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let path = root.join("config.json");
        std::fs::write(&path, "{ half-written").expect("write corrupt fixture");

        let (_, resolved, existed, error) = try_load_config(Some(&path));
        assert_eq!(resolved, Some(path.clone()));
        assert!(existed);
        assert!(error.is_some());
        assert_eq!(
            std::fs::read_to_string(&path).expect("original remains"),
            "{ half-written"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn session_options_reflect_romaji_toggles() {
        let mut config = KotohaConfig {
            romaji_numeric_punctuation: false,
            romaji_www_literal: false,
            romaji_mb_mp_n: false,
            ..KotohaConfig::default()
        };
        let options = session_options(&config);
        assert!(!options.romaji.numeric_punctuation);
        assert!(!options.romaji.www_literal);
        assert!(!options.romaji.mb_mp_n);
        assert!(options.romaji.auto_english_mix);

        config.romaji_numeric_punctuation = true;
        config.romaji_www_literal = true;
        config.romaji_mb_mp_n = true;
        let options = session_options(&config);
        assert!(options.romaji.numeric_punctuation);
        assert!(options.romaji.www_literal);
        assert!(options.romaji.mb_mp_n);
    }

    #[test]
    fn sandbox_reflects_numeric_punctuation_toggle() {
        let mut config = KotohaConfig::default();
        let enabled = evaluate_sandbox("3.14to1,000en", &config, None);
        assert!(enabled.reading.contains("3.14") || enabled.display_text.contains("3.14"));
        config.romaji_numeric_punctuation = false;
        let disabled = evaluate_sandbox("3.14to1,000en", &config, None);
        assert_ne!(enabled.reading, disabled.reading);
    }

    #[test]
    fn discover_files_with_ext_finds_nested_matches() {
        let root =
            std::env::temp_dir().join(format!("kotoha-settings-discover-{}", std::process::id()));
        let nested = root.join("a").join("b");
        std::fs::create_dir_all(&nested).expect("create fixture");
        let model = nested.join("model.gguf");
        std::fs::write(&model, b"fixture").expect("write fixture");
        std::fs::write(nested.join("ignored.bin"), b"fixture").expect("write fixture");
        let found = discover_files_with_ext(std::slice::from_ref(&root), "gguf", 3, 8);
        assert_eq!(found, vec![model]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn sandbox_with_context_resolves_samples_and_toggles() {
        let mut config = KotohaConfig::default();
        let mut context = ContextManager::in_memory().expect("in-memory context");

        let kyou = evaluate_sandbox_with_context("kyouhaiitenkidesu", &config, None, &mut context);
        assert_eq!(kyou.display_text, "今日はいい天気です");

        let nau = evaluate_sandbox_with_context("nau", &config, None, &mut context);
        assert_eq!(nau.display_text, "なう");
        assert!(!nau.candidates.iter().any(|c| c.starts_with("なう(")));

        let default_alias = evaluate_sandbox_with_context("doyakonga", &config, None, &mut context);
        assert_ne!(default_alias.display_text, "水瀬いのり");
        assert!(!default_alias.candidates.iter().any(|c| c == "水瀬いのり"));

        config.enable_seiyuu_aliases = true;
        config.enable_slang_conversions = true;
        config.enable_ai_model_aliases = true;
        config.enable_convenience_conversions = true;
        config.enable_datetime_candidates = true;
        context.configure_model_aliases(config.enable_ai_model_aliases, None, false);

        let sol = evaluate_sandbox_with_context("sol", &config, None, &mut context);
        assert_eq!(sol.display_text, "ChatGPT 6.2 Sol");

        let opus = evaluate_sandbox_with_context("opus", &config, None, &mut context);
        assert_eq!(opus.display_text, "Claude Opus 5.5");

        let seiyuu = evaluate_sandbox_with_context("doyakonga", &config, None, &mut context);
        assert_eq!(seiyuu.display_text, "水瀬いのり");

        let slang = evaluate_sandbox_with_context("jakushadansei", &config, None, &mut context);
        assert_eq!(slang.display_text, "弱者男性");
        assert!(slang.candidates.iter().any(|c| c == "ふにゃおす"));

        let louise = evaluate_sandbox_with_context("ruizukopipe", &config, None, &mut context);
        assert!(louise.display_text.contains("ルイズ"));

        let nau_on = evaluate_sandbox_with_context("nau", &config, None, &mut context);
        assert!(nau_on.candidates.iter().any(|c| c.starts_with("なう(")));

        let kyou_date = evaluate_sandbox_with_context("kyou", &config, None, &mut context);
        assert!(kyou_date.candidates.iter().any(|c| c.contains('/')));

        let calc = evaluate_sandbox_with_context("=12*34", &config, None, &mut context);
        assert_eq!(calc.display_text, "408");

        config.enable_seiyuu_aliases = false;
        let seiyuu_off = evaluate_sandbox_with_context("doyakonga", &config, None, &mut context);
        assert_ne!(seiyuu_off.display_text, "水瀬いのり");

        config.enable_convenience_conversions = false;
        let nau_off = evaluate_sandbox_with_context("nau", &config, None, &mut context);
        assert_eq!(nau_off.display_text, "なう");
    }

    #[test]
    fn format_unix_jst_formats_zero_and_epoch() {
        assert_eq!(format_unix_jst(0), "内蔵カタログ（未取得）");
        assert_eq!(format_unix_jst(1_700_000_000), "2023/11/15 07:13:20 JST");
    }

    #[cfg(unix)]
    #[test]
    fn discover_files_with_ext_follows_symlinked_files() {
        let root = std::env::temp_dir().join(format!(
            "kotoha-settings-symlink-{}",
            std::process::id()
        ));
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).expect("create fixture");
        let target = root.join("target.bin");
        std::fs::write(&target, b"fixture").expect("write target");
        let link = dir.join("linked.gguf");
        std::os::unix::fs::symlink(&target, &link).expect("symlink file");

        let found = discover_files_with_ext(std::slice::from_ref(&dir), "gguf", 2, 8);
        assert_eq!(found, vec![link]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn model_search_roots_cover_direct_and_models_subdirs() {
        if cfg!(windows) || cfg!(target_os = "macos") {
            return;
        }
        let lookup = |key: &str| match key {
            "HOME" => Some("/home/u".to_owned()),
            "XDG_DATA_HOME" => Some("/xdg/data".to_owned()),
            "XDG_CACHE_HOME" => Some("/xdg/cache".to_owned()),
            _ => None,
        };
        let roots = model_search_roots_with(lookup);
        for expected in [
            "/xdg/data/kotoha",
            "/xdg/data/kotoha/models",
            "/xdg/cache/kotoha",
            "/xdg/cache/kotoha/models",
            "/home/u/.local/share/kotoha",
            "/home/u/.local/share/kotoha/models",
            "/home/u/.cache/kotoha",
            "/home/u/.cache/kotoha/models",
            "/usr/share/kotoha",
            "/usr/share/kotoha/models",
            "/usr/local/share/kotoha",
            "/usr/local/share/kotoha/models",
            "/opt/kotoha",
            "/opt/kotoha/models",
            "/home/u/models",
        ] {
            assert!(
                roots.contains(&PathBuf::from(expected)),
                "missing model root: {expected}"
            );
        }
    }

    #[test]
    fn parse_system_dark_hint_handles_gsettings_and_gtk_theme() {
        assert_eq!(parse_system_dark_hint(Some("'prefer-dark'\n"), None), Some(true));
        assert_eq!(
            parse_system_dark_hint(Some("'prefer-light'\n"), Some("Adwaita-dark")),
            Some(false)
        );
        assert_eq!(
            parse_system_dark_hint(Some("'default'\n"), Some("Adwaita:dark")),
            Some(true)
        );
        assert_eq!(parse_system_dark_hint(None, Some("Breeze")), Some(false));
        assert_eq!(parse_system_dark_hint(None, None), None);
    }

    #[test]
    fn load_user_dict_for_reports_error_on_corrupt_json_and_blocks_save() {
        let root = std::env::temp_dir().join(format!(
            "kotoha-settings-corrupt-dict-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create fixture");
        let cfg_path = root.join("config.json");
        let dict_path = root.join("user_dict.json");
        std::fs::write(&dict_path, "{ broken").expect("write corrupt dict");

        let config = KotohaConfig::default();
        let (_, path, error) = load_user_dict_for(&config, &cfg_path);
        assert_eq!(path, Some(dict_path.clone()));
        assert!(error.is_some());
        assert!(!can_save_user_dict(path.is_some(), error.is_some()));
        assert!(can_save_user_dict(true, false));
        assert!(!can_save_user_dict(false, false));
        let _ = std::fs::remove_dir_all(root);
    }
}
