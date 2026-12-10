//! Shared implementation for the native Kotoha settings utility.

use std::path::{Path, PathBuf};

use kotoha_config::KotohaConfig;
use kotoha_core::{LiveSession, MemoryLexicon, RomajiOptions, SessionOptions, SessionView};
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
}

fn evaluate_with_lexicon(
    input: &str,
    config: &KotohaConfig,
    lexicon: &dyn kotoha_core::Lexicon,
) -> SandboxResult {
    let mut session = LiveSession::with_options(session_options(config));
    let mut view: SessionView = session.view();
    for ch in input.chars() {
        view = if ch.is_ascii() {
            session.push_ascii(ch, lexicon)
        } else {
            session.push_kana(&ch.to_string(), lexicon)
        };
    }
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
        candidates: view
            .candidates
            .into_iter()
            .take(config.max_candidates)
            .collect(),
    }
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

/// Recursively discovers files with an extension, bounded so model folders do
/// not make startup expensive. Hidden directories and symlink loops are not followed.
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
            } else if file_type.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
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

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
}

pub fn model_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = home_dir() {
        if cfg!(windows) {
            if let Some(local) = std::env::var_os("LOCALAPPDATA") {
                roots.push(PathBuf::from(local).join("kotoha").join("models"));
            }
            roots.push(home.join("models"));
            roots.push(home.join("Models"));
        } else if cfg!(target_os = "macos") {
            roots.push(
                home.join("Library")
                    .join("Application Support")
                    .join("kotoha")
                    .join("models"),
            );
            roots.push(home.join("models"));
        } else {
            roots.push(home.join(".local/share/kotoha/models"));
            roots.push(home.join(".cache/kotoha/models"));
            roots.push(home.join("models"));
            roots.push(home.join("Models"));
        }
    }
    if cfg!(windows) {
        roots.push(PathBuf::from(r"C:\ProgramData\kotoha\models"));
    } else if cfg!(target_os = "macos") {
        roots.push(PathBuf::from("/usr/local/share/kotoha/models"));
    } else {
        roots.push(PathBuf::from("/usr/share/kotoha/models"));
        roots.push(PathBuf::from("/opt/kotoha/models"));
    }
    roots
}

pub fn dict_search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(data) = kotoha_config::data_dir() {
        roots.push(data);
    }
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            roots.push(PathBuf::from(local).join("kotoha"));
        }
        roots.push(PathBuf::from(r"C:\ProgramData\kotoha"));
    } else if cfg!(target_os = "macos") {
        roots.push(PathBuf::from("/usr/local/share/kotoha"));
    } else {
        roots.push(PathBuf::from("/usr/share/kotoha"));
        roots.push(PathBuf::from("/usr/local/share/kotoha"));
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
        candidates.push(path.clone());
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
    discover_files_with_ext(&model_search_roots(), "gguf", 3, 24)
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
}
