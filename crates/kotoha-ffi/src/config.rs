//! Runtime configuration for the Fcitx5 frontend.
//!
//! The addon never parses JSON itself: the shared library owns one small
//! configuration file (`$XDG_CONFIG_HOME/kotoha/config.json`) and exposes the
//! resolved dictionary path, so the C++ side only has to call
//! `kotoha_default_dict_path()`.
//!
//! Explicit environment variables always win over the file, which keeps the
//! CTest fixtures and ad-hoc `KOTOHA_MODEL_PATH=...` experiments working
//! without touching the user's configuration.

use std::path::{Path, PathBuf};

use kotoha_neural::PromptFormat;
use serde::Deserialize;

/// Overrides the configuration file location.
pub(crate) const CONFIG_PATH_ENV: &str = "KOTOHA_CONFIG_PATH";
/// Overrides the compiled dictionary location.
pub(crate) const DICT_PATH_ENV: &str = "KOTOHA_DICT_PATH";
/// Overrides the GGUF model location.
pub(crate) const MODEL_PATH_ENV: &str = "KOTOHA_MODEL_PATH";
/// Overrides the history database location; `:memory:` keeps it in RAM.
pub(crate) const HISTORY_DB_ENV: &str = "KOTOHA_HISTORY_DB";
/// Explicit opt-in for the RAM-only clipboard vocabulary.
pub(crate) const CLIPBOARD_ENV: &str = "KOTOHA_CLIPBOARD_RAG";
/// GPU layers handed to llama.cpp.
pub(crate) const NGL_ENV: &str = "KOTOHA_NGL";
/// Threads handed to llama.cpp.
pub(crate) const THREADS_ENV: &str = "KOTOHA_THREADS";
/// Chooses the composition presentation style.
pub(crate) const COMPOSITION_STYLE_ENV: &str = "KOTOHA_COMPOSITION_STYLE";

/// Sentinel that keeps the history in RAM.
pub(crate) const IN_MEMORY_HISTORY: &str = ":memory:";
/// Default compiled dictionary installed by the Arch package.
pub(crate) const SYSTEM_DICT_PATH: &str = "/usr/share/kotoha/mozc.kdict";
/// Default compiled dictionary under the user's data directory.
const USER_DICT_SUFFIX: &str = "kotoha/mozc.kdict";

/// How the neural stage formats its prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PromptFormatSetting {
    /// `KotohaZenz` for a Kotoha Ultra checkpoint, `KotohaV1` for a
    /// Kotoha/LFM2 checkpoint, and `ZenzV3` otherwise.
    #[default]
    Auto,
    KotohaV1,
    KotohaZenz,
    ZenzV3,
}

impl PromptFormatSetting {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "detect" => Some(Self::Auto),
            "kotoha" | "kotoha_v1" | "kotohav1" | "lfm2" => Some(Self::KotohaV1),
            "kotoha-zenz" | "kotoha_zenz" | "kotohazenz" | "zenz-kotoha" | "zenz_kotoha" => {
                Some(Self::KotohaZenz)
            }
            "zenz" | "zenz_v3" | "zenzv3" => Some(Self::ZenzV3),
            _ => None,
        }
    }

    /// Resolves `Auto` from the checkpoint filename with the same detection
    /// order as the neural crate.
    pub(crate) fn resolve(self, model_path: Option<&Path>) -> PromptFormat {
        match self {
            Self::KotohaV1 => PromptFormat::KotohaV1,
            Self::KotohaZenz => PromptFormat::KotohaZenz,
            Self::ZenzV3 => PromptFormat::ZenzV3,
            Self::Auto => model_path.map_or(PromptFormat::ZenzV3, PromptFormat::detect_from_path),
        }
    }
}

/// How a composition is presented while typing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum CompositionStyle {
    /// Mozc-style hiragana preedit with whole-sentence live suggestions.
    Mozc,
    /// Keep the lattice conversion visible in the preedit while typing.
    #[default]
    Live,
}

impl CompositionStyle {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "mozc" | "hiragana" => Some(Self::Mozc),
            "live" | "auto" => Some(Self::Live),
            _ => None,
        }
    }
}

/// The resolved runtime configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KotohaConfig {
    /// Compiled dictionary; when absent the user and system defaults apply.
    pub(crate) dict_path: Option<PathBuf>,
    /// GGUF checkpoint for the neural stage.
    pub(crate) model_path: Option<PathBuf>,
    /// Prompt template used by the neural stage.
    pub(crate) prompt_format: PromptFormatSetting,
    /// Layers offloaded to the GPU.
    pub(crate) ngl: i32,
    /// CPU threads used by llama.cpp.
    pub(crate) threads: i32,
    /// Whether the neural rescorer may be loaded at all.
    pub(crate) enable_neural: bool,
    /// Opt-in RAM-only clipboard vocabulary.
    pub(crate) enable_clipboard_rag: bool,
    /// History database path, or `:memory:` to disable persistence.
    pub(crate) history_db_path: Option<String>,
    /// Composition presentation style.
    pub(crate) composition_style: CompositionStyle,
}

impl Default for KotohaConfig {
    fn default() -> Self {
        Self {
            dict_path: None,
            model_path: None,
            prompt_format: PromptFormatSetting::Auto,
            ngl: 99,
            threads: 4,
            enable_neural: true,
            enable_clipboard_rag: false,
            history_db_path: None,
            composition_style: CompositionStyle::Live,
        }
    }
}

/// The on-disk shape. Every key is optional so a partial file never fails to
/// load and always falls back to the documented defaults.
#[derive(Debug, Default, Deserialize)]
struct RawConfig {
    dict_path: Option<PathBuf>,
    model_path: Option<PathBuf>,
    prompt_format: Option<String>,
    ngl: Option<i32>,
    threads: Option<i32>,
    enable_neural: Option<bool>,
    enable_clipboard_rag: Option<bool>,
    history_db_path: Option<String>,
    composition_style: Option<String>,
}

impl KotohaConfig {
    fn from_raw(raw: RawConfig) -> Self {
        let defaults = Self::default();
        let prompt_format = match raw.prompt_format.as_deref() {
            Some(value) => PromptFormatSetting::parse(value).unwrap_or_else(|| {
                crate::warn(format_args!(
                    "unknown prompt_format \"{value}\" in config; using auto detection"
                ));
                PromptFormatSetting::Auto
            }),
            None => defaults.prompt_format,
        };
        Self {
            dict_path: raw.dict_path.filter(|path| !path.as_os_str().is_empty()),
            model_path: raw.model_path.filter(|path| !path.as_os_str().is_empty()),
            prompt_format,
            ngl: raw.ngl.filter(|value| *value >= 0).unwrap_or(defaults.ngl),
            threads: raw
                .threads
                .filter(|value| *value > 0)
                .unwrap_or(defaults.threads),
            enable_neural: raw.enable_neural.unwrap_or(defaults.enable_neural),
            enable_clipboard_rag: raw
                .enable_clipboard_rag
                .unwrap_or(defaults.enable_clipboard_rag),
            history_db_path: raw
                .history_db_path
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty()),
            composition_style: match raw.composition_style.as_deref() {
                Some(value) => CompositionStyle::parse(value).unwrap_or_else(|| {
                    crate::warn(format_args!(
                        "unknown composition_style \"{value}\" in config; using mozc"
                    ));
                    CompositionStyle::Mozc
                }),
                None => defaults.composition_style,
            },
        }
    }

    /// Parses a configuration document, without consulting the environment.
    pub(crate) fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let raw: RawConfig = serde_json::from_str(json)?;
        Ok(Self::from_raw(raw))
    }

    /// Defaults plus explicit environment overrides, without touching the
    /// filesystem. Used by the configuration tests and as the base layer of
    /// [`KotohaConfig::load_with`].
    #[cfg(test)]
    pub(crate) fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self::default().with_env_overrides(&lookup)
    }

    /// Applies the explicit environment overrides on top of the file values.
    pub(crate) fn with_env_overrides(mut self, lookup: impl Fn(&str) -> Option<String>) -> Self {
        if let Some(path) = lookup(DICT_PATH_ENV).and_then(trimmed_path) {
            self.dict_path = Some(path);
        }
        if let Some(path) = lookup(MODEL_PATH_ENV).and_then(trimmed_path) {
            self.model_path = Some(path);
        }
        if let Some(ngl) = lookup(NGL_ENV).and_then(parse_non_negative) {
            self.ngl = ngl;
        }
        if let Some(threads) = lookup(THREADS_ENV).and_then(parse_non_negative) {
            self.threads = threads.max(1);
        }
        if let Some(history) = lookup(HISTORY_DB_ENV).and_then(trimmed_string) {
            self.history_db_path = Some(history);
        }
        if let Some(clipboard) = lookup(CLIPBOARD_ENV).and_then(trimmed_string) {
            self.enable_clipboard_rag = truthy(&clipboard);
        }
        if let Some(style) = lookup(COMPOSITION_STYLE_ENV).and_then(trimmed_string) {
            if let Some(style) = CompositionStyle::parse(&style) {
                self.composition_style = style;
            } else {
                crate::warn(format_args!(
                    "unknown KOTOHA_COMPOSITION_STYLE \"{style}\"; keeping the configured style"
                ));
            }
        }
        self
    }

    /// Loads the configuration file, then applies environment overrides.
    pub(crate) fn load() -> Self {
        Self::load_with(
            |key| std::env::var(key).ok(),
            |path| std::fs::read_to_string(path).ok(),
        )
    }

    /// Testable variant of [`KotohaConfig::load`]: `read` returns the contents
    /// of a configuration path, or `None` when the file does not exist.
    pub(crate) fn load_with(
        lookup: impl Fn(&str) -> Option<String>,
        mut read: impl FnMut(&Path) -> Option<String>,
    ) -> Self {
        let mut config = match config_path(&lookup) {
            Some(path) => match read(&path) {
                Some(contents) => Self::from_json(&contents).unwrap_or_else(|error| {
                    crate::warn(format_args!(
                        "configuration {} is not valid JSON ({error}); using defaults",
                        path.display()
                    ));
                    Self::default()
                }),
                None => Self::default(),
            },
            None => Self::default(),
        };
        config = config.with_env_overrides(&lookup);
        config.expand_home(&lookup)
    }

    /// Expands a leading `~` in the path fields, so the example configuration
    /// can point at a per-user model without hard-coding a home directory.
    fn expand_home(mut self, lookup: impl Fn(&str) -> Option<String>) -> Self {
        let home = lookup("HOME").and_then(trimmed_path);
        let expand = |path: PathBuf| match home.clone() {
            Some(home) => expand_tilde(path, &home),
            None => path,
        };
        self.dict_path = self.dict_path.map(expand);
        self.model_path = self.model_path.map(expand);
        self.history_db_path = self.history_db_path.map(|path| {
            if path == IN_MEMORY_HISTORY {
                path
            } else {
                expand(PathBuf::from(path)).to_string_lossy().into_owned()
            }
        });
        self
    }

    /// Resolved history database location. `None` keeps the history in RAM.
    pub(crate) fn history_path(&self, lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
        match self.history_db_path.as_deref() {
            Some(IN_MEMORY_HISTORY) => None,
            Some(path) => Some(PathBuf::from(path)),
            None => data_home(&lookup).map(|home| home.join("kotoha").join("history.db")),
        }
    }

    /// Dictionary candidates in priority order: explicit paths first, then the
    /// per-user data directory, then the packaged system location.
    pub(crate) fn dict_candidates(&self, lookup: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(3);
        if let Some(path) = self.dict_path.clone() {
            candidates.push(path);
        }
        if let Some(home) = data_home(&lookup) {
            candidates.push(home.join(USER_DICT_SUFFIX));
        }
        candidates.push(PathBuf::from(SYSTEM_DICT_PATH));
        candidates
    }

    /// Resolved dictionary path: the first candidate that exists, else the
    /// system path so the addon can report a meaningful "not found" message.
    pub(crate) fn resolve_dict_path(&self, lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
        let candidates = self.dict_candidates(&lookup);
        let found = candidates.iter().find(|path| path.is_file()).cloned();
        found.unwrap_or_else(|| {
            candidates
                .last()
                .cloned()
                .unwrap_or_else(|| PathBuf::from(SYSTEM_DICT_PATH))
        })
    }
}

/// `~/models/x.gguf` -> `<home>/models/x.gguf`; every other path is unchanged.
fn expand_tilde(path: PathBuf, home: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path;
    };
    let Some(rest) = text.strip_prefix('~') else {
        return path;
    };
    let rest = rest.strip_prefix('/').unwrap_or(rest);
    if rest.is_empty() {
        return home.to_path_buf();
    }
    home.join(rest)
}

fn trimmed_string(value: String) -> Option<String> {
    let trimmed = value.trim().to_owned();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn trimmed_path(value: String) -> Option<PathBuf> {
    trimmed_string(value).map(PathBuf::from)
}

fn parse_non_negative(value: String) -> Option<i32> {
    value.trim().parse::<i32>().ok().filter(|value| *value >= 0)
}

fn truthy(value: &str) -> bool {
    value == "1" || value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("yes")
}

/// `$XDG_CONFIG_HOME/kotoha/config.json`, else `~/.config/kotoha/config.json`.
fn config_path(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(explicit) = lookup(CONFIG_PATH_ENV).and_then(trimmed_path) {
        return Some(explicit);
    }
    let base = lookup("XDG_CONFIG_HOME")
        .and_then(trimmed_path)
        .or_else(|| {
            lookup("HOME")
                .and_then(trimmed_path)
                .map(|home| home.join(".config"))
        })?;
    Some(base.join("kotoha").join("config.json"))
}

/// `$XDG_DATA_HOME`, else `~/.local/share`.
fn data_home(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    lookup("XDG_DATA_HOME").and_then(trimmed_path).or_else(|| {
        lookup("HOME")
            .and_then(trimmed_path)
            .map(|home| home.join(".local/share"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        move |key| {
            pairs
                .iter()
                .find(|(candidate, _)| candidate == key)
                .map(|(_, value)| value.clone())
        }
    }

    #[test]
    fn empty_configuration_uses_documented_defaults() {
        let config = KotohaConfig::from_json("{}").expect("empty object is valid");
        assert_eq!(config, KotohaConfig::default());
        assert_eq!(config.ngl, 99);
        assert_eq!(config.threads, 4);
        assert!(config.enable_neural);
        assert!(!config.enable_clipboard_rag);
        assert_eq!(config.prompt_format, PromptFormatSetting::Auto);
        assert_eq!(config.composition_style, CompositionStyle::Live);
        assert_eq!(
            CompositionStyle::parse("hiragana"),
            Some(CompositionStyle::Mozc)
        );
        assert_eq!(
            CompositionStyle::parse("auto"),
            Some(CompositionStyle::Live)
        );
    }

    #[test]
    fn configuration_file_values_are_parsed() {
        let config = KotohaConfig::from_json(
            r#"{
                "dict_path": "/opt/kotoha/mozc.kdict",
                "model_path": "/opt/models/kotoha-lfm2-350m-Q4_K_M.gguf",
                "prompt_format": "kotoha_v1",
                "ngl": 0,
                "threads": 8,
                "enable_neural": false,
                "enable_clipboard_rag": true,
                "history_db_path": ":memory:",
                "composition_style": "live"
            }"#,
        )
        .expect("valid configuration");
        assert_eq!(
            config.dict_path,
            Some(PathBuf::from("/opt/kotoha/mozc.kdict"))
        );
        assert_eq!(
            config.model_path,
            Some(PathBuf::from("/opt/models/kotoha-lfm2-350m-Q4_K_M.gguf"))
        );
        assert_eq!(config.prompt_format, PromptFormatSetting::KotohaV1);
        assert_eq!(config.ngl, 0);
        assert_eq!(config.threads, 8);
        assert!(!config.enable_neural);
        assert!(config.enable_clipboard_rag);
        assert_eq!(config.history_db_path.as_deref(), Some(IN_MEMORY_HISTORY));
        assert_eq!(config.composition_style, CompositionStyle::Live);
    }

    #[test]
    fn configuration_file_is_read_and_env_overrides_win() {
        let mut seen_paths = Vec::new();
        let document = r#"{"ngl": 12, "threads": 2, "model_path": "/models/zenz.gguf"}"#;
        let config = KotohaConfig::load_with(env(&[("HOME", "/home/tester")]), |path| {
            seen_paths.push(path.to_path_buf());
            Some(document.to_owned())
        });
        assert_eq!(
            seen_paths,
            vec![PathBuf::from("/home/tester/.config/kotoha/config.json")],
            "the configuration path is XDG based"
        );
        assert_eq!(config.ngl, 12);
        assert_eq!(config.threads, 2);
        assert_eq!(config.model_path, Some(PathBuf::from("/models/zenz.gguf")));
        assert!(!config.enable_clipboard_rag);

        let overridden = KotohaConfig::load_with(
            env(&[
                ("HOME", "/home/tester"),
                (NGL_ENV, "3"),
                (THREADS_ENV, "6"),
                (MODEL_PATH_ENV, " /models/env.gguf "),
                (CLIPBOARD_ENV, "true"),
                (HISTORY_DB_ENV, "/tmp/env.db"),
                (COMPOSITION_STYLE_ENV, "live"),
            ]),
            |_| Some(document.to_owned()),
        );
        assert_eq!(overridden.ngl, 3, "KOTOHA_NGL overrides the file");
        assert_eq!(overridden.threads, 6, "KOTOHA_THREADS overrides the file");
        assert_eq!(
            overridden.model_path,
            Some(PathBuf::from("/models/env.gguf"))
        );
        assert!(overridden.enable_clipboard_rag);
        assert_eq!(overridden.history_db_path.as_deref(), Some("/tmp/env.db"));
        assert_eq!(overridden.composition_style, CompositionStyle::Live);
    }

    #[test]
    fn explicit_config_path_wins_over_xdg() {
        let mut paths = Vec::new();
        let config = KotohaConfig::load_with(
            env(&[
                ("HOME", "/home/tester"),
                ("XDG_CONFIG_HOME", "/var/config"),
                (CONFIG_PATH_ENV, "/etc/kotoha/config.json"),
            ]),
            |path| {
                paths.push(path.to_path_buf());
                Some(r#"{"threads": 5}"#.to_owned())
            },
        );
        assert_eq!(paths, vec![PathBuf::from("/etc/kotoha/config.json")]);
        assert_eq!(config.threads, 5);
    }

    #[test]
    fn missing_configuration_file_keeps_defaults() {
        let config = KotohaConfig::load_with(env(&[("XDG_CONFIG_HOME", "/var/config")]), |_| None);
        assert_eq!(config, KotohaConfig::default());
    }

    #[test]
    fn invalid_configuration_json_degrades_to_defaults() {
        let config = KotohaConfig::load_with(env(&[("HOME", "/home/tester")]), |_| {
            Some("{ not json".to_owned())
        });
        assert_eq!(config, KotohaConfig::default());
    }

    #[test]
    fn prompt_format_auto_detects_kotoha_and_lfm2_checkpoints() {
        assert_eq!(
            PromptFormatSetting::Auto
                .resolve(Some(Path::new("/models/kotoha-ultra-310m-v1-Q8_0.gguf"))),
            PromptFormat::KotohaZenz
        );
        assert_eq!(
            PromptFormatSetting::Auto
                .resolve(Some(Path::new("/models/kotoha-lfm2-350m-Q4_K_M.gguf"))),
            PromptFormat::KotohaV1
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve(Some(Path::new("/models/LFM2-1.2B.gguf"))),
            PromptFormat::KotohaV1
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve(Some(Path::new("/models/zenz-v3.gguf"))),
            PromptFormat::ZenzV3
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve(None),
            PromptFormat::ZenzV3
        );
        assert_eq!(
            PromptFormatSetting::ZenzV3.resolve(Some(Path::new("kotoha.gguf"))),
            PromptFormat::ZenzV3,
            "an explicit format always wins"
        );
        assert_eq!(
            PromptFormatSetting::parse("kotoha-zenz"),
            Some(PromptFormatSetting::KotohaZenz)
        );
        assert_eq!(
            PromptFormatSetting::KotohaZenz.resolve(Some(Path::new("zenz.gguf"))),
            PromptFormat::KotohaZenz,
            "an explicit KotohaZenz format always wins"
        );
    }

    #[test]
    fn history_path_honours_env_xdg_memory_and_defaults() {
        let config = KotohaConfig::from_lookup(env(&[("HOME", "/home/tester")]));
        assert_eq!(
            config.history_path(env(&[("HOME", "/home/tester")])),
            Some(PathBuf::from("/home/tester/.local/share/kotoha/history.db"))
        );

        let memory = KotohaConfig::from_lookup(env(&[(HISTORY_DB_ENV, IN_MEMORY_HISTORY)]));
        assert_eq!(memory.history_path(env(&[])), None);

        let explicit = KotohaConfig::from_lookup(env(&[(HISTORY_DB_ENV, " /tmp/custom.db ")]));
        assert_eq!(
            explicit.history_path(env(&[])),
            Some(PathBuf::from("/tmp/custom.db"))
        );

        let xdg = KotohaConfig::from_lookup(env(&[("XDG_DATA_HOME", "/var/data")]));
        assert_eq!(
            xdg.history_path(env(&[("XDG_DATA_HOME", "/var/data")])),
            Some(PathBuf::from("/var/data/kotoha/history.db"))
        );
        assert_eq!(
            KotohaConfig::default().history_path(env(&[])),
            None,
            "without a data home there is nothing to persist"
        );
    }

    #[test]
    fn dictionary_candidates_follow_env_config_user_then_system() {
        let config = KotohaConfig::from_lookup(env(&[
            ("HOME", "/home/tester"),
            (DICT_PATH_ENV, "/opt/kotoha/explicit.kdict"),
        ]));
        let candidates = config.dict_candidates(env(&[("HOME", "/home/tester")]));
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/opt/kotoha/explicit.kdict"),
                PathBuf::from("/home/tester/.local/share/kotoha/mozc.kdict"),
                PathBuf::from("/usr/share/kotoha/mozc.kdict"),
            ]
        );

        let file_config = KotohaConfig::from_json(r#"{"dict_path": "/etc/kotoha/mozc.kdict"}"#)
            .expect("valid configuration");
        assert_eq!(
            file_config.dict_candidates(env(&[("HOME", "/home/tester")])),
            vec![
                PathBuf::from("/etc/kotoha/mozc.kdict"),
                PathBuf::from("/home/tester/.local/share/kotoha/mozc.kdict"),
                PathBuf::from("/usr/share/kotoha/mozc.kdict"),
            ]
        );
    }

    #[test]
    fn leading_tilde_is_expanded_against_home() {
        let config = KotohaConfig::load_with(env(&[("HOME", "/home/tester")]), |_| {
            Some(
                r#"{"model_path": "~/models/kotoha.gguf",
                        "dict_path": "~/kotoha/mozc.kdict",
                        "history_db_path": "~/kotoha/history.db"}"#
                    .to_owned(),
            )
        });
        assert_eq!(
            config.model_path,
            Some(PathBuf::from("/home/tester/models/kotoha.gguf"))
        );
        assert_eq!(
            config.dict_path,
            Some(PathBuf::from("/home/tester/kotoha/mozc.kdict"))
        );
        assert_eq!(
            config.history_db_path.as_deref(),
            Some("/home/tester/kotoha/history.db")
        );

        let memory = KotohaConfig::load_with(env(&[("HOME", "/home/tester")]), |_| {
            Some(r#"{"history_db_path": ":memory:"}"#.to_owned())
        });
        assert_eq!(memory.history_db_path.as_deref(), Some(IN_MEMORY_HISTORY));
        assert_eq!(memory.history_path(env(&[])), None);

        assert_eq!(
            expand_tilde(
                PathBuf::from("/absolute/path.gguf"),
                Path::new("/home/tester")
            ),
            PathBuf::from("/absolute/path.gguf"),
            "absolute paths are untouched"
        );
    }

    #[test]
    fn invalid_numeric_values_fall_back_to_defaults() {
        let config =
            KotohaConfig::from_json(r#"{"ngl": -5, "threads": 0}"#).expect("valid configuration");
        assert_eq!(config.ngl, 99);
        assert_eq!(config.threads, 4);

        let env_config = KotohaConfig::from_lookup(env(&[(NGL_ENV, "nope"), (THREADS_ENV, "0")]));
        assert_eq!(env_config.ngl, 99);
        assert_eq!(env_config.threads, 1, "zero threads is clamped to one");
    }
}
