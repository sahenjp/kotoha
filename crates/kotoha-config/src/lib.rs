//! Shared, zero-bloat runtime configuration for every Kotoha frontend.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Overrides the configuration file location.
pub const CONFIG_PATH_ENV: &str = "KOTOHA_CONFIG_PATH";
/// Overrides the compiled dictionary location.
pub const DICT_PATH_ENV: &str = "KOTOHA_DICT_PATH";
/// Overrides the GGUF model location.
pub const MODEL_PATH_ENV: &str = "KOTOHA_MODEL_PATH";
/// Overrides the history database location; `:memory:` keeps it in RAM.
pub const HISTORY_DB_ENV: &str = "KOTOHA_HISTORY_DB";
/// Explicit opt-in for the RAM-only clipboard vocabulary.
pub const CLIPBOARD_ENV: &str = "KOTOHA_CLIPBOARD_RAG";
/// GPU layers handed to llama.cpp.
pub const NGL_ENV: &str = "KOTOHA_NGL";
/// Threads handed to llama.cpp.
pub const THREADS_ENV: &str = "KOTOHA_THREADS";
/// Chooses the composition presentation style.
pub const COMPOSITION_STYLE_ENV: &str = "KOTOHA_COMPOSITION_STYLE";

/// Sentinel that keeps the history in RAM.
pub const IN_MEMORY_HISTORY: &str = ":memory:";

const CONFIG_FILE: &str = "config.json";
const DICT_FILE: &str = "mozc.kdict";
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// How the neural stage formats its prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormatSetting {
    /// Detect the prompt family from the checkpoint filename.
    #[default]
    #[serde(alias = "detect")]
    Auto,
    #[serde(alias = "kotoha", alias = "kotohav1", alias = "lfm2")]
    KotohaV1,
    #[serde(
        alias = "kotoha-zenz",
        alias = "kotohazenz",
        alias = "zenz-kotoha",
        alias = "zenz_kotoha"
    )]
    KotohaZenz,
    #[serde(alias = "zenz", alias = "zenzv3")]
    ZenzV3,
}

impl PromptFormatSetting {
    /// Parses the documented aliases in addition to the serde spellings.
    pub fn parse(value: &str) -> Option<Self> {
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

    /// Resolves `Auto` from the checkpoint filename; explicit formats win.
    pub fn resolve_auto(self, model_path: Option<&Path>) -> Self {
        if self != Self::Auto {
            return self;
        }
        let Some(path) = model_path else {
            return Self::ZenzV3;
        };
        let filename = path.file_name().unwrap_or_default().to_ascii_lowercase();
        let filename = filename.to_string_lossy();
        if filename.contains("kotoha-ultra")
            || filename.contains("kotoha_ultra")
            || filename.contains("zenz-kotoha")
        {
            Self::KotohaZenz
        } else if filename.contains("kotoha") || filename.contains("lfm2") {
            Self::KotohaV1
        } else {
            Self::ZenzV3
        }
    }

    /// Stable JSON/config spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::KotohaV1 => "kotoha_v1",
            Self::KotohaZenz => "kotoha_zenz",
            Self::ZenzV3 => "zenz_v3",
        }
    }
}

impl<'de> Deserialize<'de> for PromptFormatSetting {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(Self::parse(&value).unwrap_or_default())
    }
}

/// How a composition is presented while typing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompositionStyle {
    /// Keep the lattice conversion visible in the preedit while typing.
    #[default]
    #[serde(alias = "auto")]
    Live,
    /// Mozc-style hiragana preedit with whole-sentence live suggestions.
    #[serde(alias = "hiragana")]
    Mozc,
}

impl CompositionStyle {
    /// Parses the documented aliases.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "mozc" | "hiragana" => Some(Self::Mozc),
            "live" | "auto" => Some(Self::Live),
            _ => None,
        }
    }

    /// Stable JSON/config spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Mozc => "mozc",
        }
    }
}

impl<'de> Deserialize<'de> for CompositionStyle {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(Self::parse(&value).unwrap_or_default())
    }
}

/// Theme preference for the settings UI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    System,
    #[default]
    Light,
    Dark,
}

impl ThemeMode {
    /// Parses a theme spelling.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "system" => Some(Self::System),
            "light" => Some(Self::Light),
            "dark" => Some(Self::Dark),
            _ => None,
        }
    }

    /// Stable JSON/config spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }
}

impl<'de> Deserialize<'de> for ThemeMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Ok(Self::parse(&value).unwrap_or_default())
    }
}

/// The resolved runtime configuration. Missing keys always fall back to the
/// documented defaults, so partial hand-written files are valid.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct KotohaConfig {
    // Input and romaji.
    pub composition_style: CompositionStyle,
    pub romaji_numeric_punctuation: bool,
    pub romaji_www_literal: bool,
    pub romaji_mb_mp_n: bool,
    pub auto_english_mix: bool,
    pub hiragana_backspace: bool,
    pub shift_space_fullwidth: bool,

    // Auto-commit behavior consumed by frontends.
    pub auto_commit_on_candidate_pick: bool,
    pub auto_commit_on_sentence_end: bool,
    pub auto_commit_on_focus_out: bool,

    // Predictions and segmentation.
    pub enable_predictions: bool,
    pub enable_embedding_prediction: bool,
    pub enable_tab_completion: bool,
    pub enable_typo_correction: bool,
    pub enable_datetime_candidates: bool,
    pub enable_kototok_segmentation: bool,
    pub max_candidates: usize,

    // AI neural engine.
    pub enable_neural: bool,
    pub model_path: Option<PathBuf>,
    pub prompt_format: PromptFormatSetting,
    pub ngl: i32,
    pub threads: i32,
    pub neural_max_context_chars: usize,

    // Dictionary, history, and privacy.
    pub dict_path: Option<PathBuf>,
    pub user_dict_path: Option<PathBuf>,
    pub enable_seiyuu_aliases: bool,
    pub enable_slang_conversions: bool,
    pub enable_otaku_correction: bool,
    pub enable_convenience_conversions: bool,
    pub enable_ai_model_aliases: bool,
    pub auto_fetch_ai_models: bool,
    pub enable_history: bool,
    pub enable_auto_learning: bool,
    pub history_db_path: Option<String>,
    pub enable_clipboard_rag: bool,

    // Settings UI.
    pub ui_theme: ThemeMode,
}

impl Default for KotohaConfig {
    fn default() -> Self {
        Self {
            composition_style: CompositionStyle::Live,
            romaji_numeric_punctuation: true,
            romaji_www_literal: true,
            romaji_mb_mp_n: true,
            auto_english_mix: true,
            hiragana_backspace: true,
            shift_space_fullwidth: true,
            auto_commit_on_candidate_pick: true,
            auto_commit_on_sentence_end: true,
            auto_commit_on_focus_out: true,
            enable_predictions: false,
            enable_embedding_prediction: false,
            enable_tab_completion: false,
            enable_typo_correction: true,
            enable_datetime_candidates: false,
            enable_kototok_segmentation: true,
            max_candidates: 9,
            enable_neural: true,
            model_path: None,
            prompt_format: PromptFormatSetting::Auto,
            ngl: 99,
            threads: 4,
            neural_max_context_chars: 48,
            dict_path: None,
            user_dict_path: None,
            enable_seiyuu_aliases: false,
            enable_slang_conversions: false,
            enable_otaku_correction: false,
            enable_convenience_conversions: false,
            enable_ai_model_aliases: false,
            auto_fetch_ai_models: false,
            enable_history: true,
            enable_auto_learning: true,
            history_db_path: None,
            enable_clipboard_rag: false,
            ui_theme: ThemeMode::Light,
        }
    }
}

/// Every editable configuration key in display order.
pub const EDITABLE_KEYS: &[&str] = &[
    "composition_style",
    "romaji_numeric_punctuation",
    "romaji_www_literal",
    "romaji_mb_mp_n",
    "auto_english_mix",
    "hiragana_backspace",
    "shift_space_fullwidth",
    "auto_commit_on_candidate_pick",
    "auto_commit_on_sentence_end",
    "auto_commit_on_focus_out",
    "enable_predictions",
    "enable_embedding_prediction",
    "enable_tab_completion",
    "enable_typo_correction",
    "enable_datetime_candidates",
    "enable_kototok_segmentation",
    "max_candidates",
    "enable_neural",
    "model_path",
    "prompt_format",
    "ngl",
    "threads",
    "neural_max_context_chars",
    "dict_path",
    "user_dict_path",
    "enable_seiyuu_aliases",
    "enable_slang_conversions",
    "enable_otaku_correction",
    "enable_convenience_conversions",
    "enable_ai_model_aliases",
    "auto_fetch_ai_models",
    "enable_history",
    "enable_auto_learning",
    "history_db_path",
    "enable_clipboard_rag",
    "ui_theme",
];

impl KotohaConfig {
    /// Every key accepted by [`KotohaConfig::get_field`] and
    /// [`KotohaConfig::set_field`], in stable display order.
    pub fn all_keys() -> &'static [&'static str] {
        EDITABLE_KEYS
    }

    /// Parses a configuration document, without consulting the environment.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut config: Self = serde_json::from_str(without_utf8_bom(json))?;
        config.sanitize();
        Ok(config)
    }

    /// Serializes the complete configuration as stable pretty JSON.
    pub fn to_pretty_json(&self) -> String {
        let mut sanitized = self.clone();
        sanitized.sanitize();
        serde_json::to_string_pretty(&sanitized).expect("configuration serialization is infallible")
    }

    /// Defaults plus explicit environment overrides, without touching the
    /// filesystem.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self::default().with_env_overrides(lookup)
    }

    /// Applies the explicit environment overrides on top of the file values.
    pub fn with_env_overrides(mut self, lookup: impl Fn(&str) -> Option<String>) -> Self {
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
        if let Some(style) = lookup(COMPOSITION_STYLE_ENV).and_then(trimmed_string)
            && let Some(style) = CompositionStyle::parse(&style)
        {
            self.composition_style = style;
        }
        self.sanitize();
        self
    }

    /// Loads one configuration file and expands `~/`, without env overrides.
    ///
    /// Returns `Ok(None)` when the file does not exist so interactive editors
    /// can save user changes without baking transient `KOTOHA_*` env vars.
    pub fn try_load_file_from_path(path: &Path) -> Result<Option<Self>, String> {
        let contents = match std::fs::read_to_string(path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("{}: {error}", path.display())),
        };
        let config =
            Self::from_json(&contents).map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(Some(config.expand_home(env_lookup)))
    }

    /// Loads one explicit configuration file, then applies environment overrides.
    ///
    /// Returns `Ok(None)` when the file does not exist. I/O and JSON parse
    /// failures are reported so callers can protect a corrupt user file instead
    /// of silently replacing it with defaults.
    pub fn try_load_from_path(path: &Path) -> Result<Option<Self>, String> {
        Ok(Self::try_load_file_from_path(path)?
            .map(|config| config.with_env_overrides(env_lookup).expand_home(env_lookup)))
    }

    /// Lists `KOTOHA_*` environment variables currently overriding file values.
    pub fn active_env_override_keys(lookup: impl Fn(&str) -> Option<String>) -> Vec<&'static str> {
        let mut active = Vec::new();
        if lookup(DICT_PATH_ENV).and_then(trimmed_path).is_some() {
            active.push(DICT_PATH_ENV);
        }
        if lookup(MODEL_PATH_ENV).and_then(trimmed_path).is_some() {
            active.push(MODEL_PATH_ENV);
        }
        if lookup(NGL_ENV).and_then(parse_non_negative).is_some() {
            active.push(NGL_ENV);
        }
        if lookup(THREADS_ENV).and_then(parse_non_negative).is_some() {
            active.push(THREADS_ENV);
        }
        if lookup(HISTORY_DB_ENV).and_then(trimmed_string).is_some() {
            active.push(HISTORY_DB_ENV);
        }
        if lookup(CLIPBOARD_ENV).and_then(trimmed_string).is_some() {
            active.push(CLIPBOARD_ENV);
        }
        if lookup(COMPOSITION_STYLE_ENV)
            .and_then(trimmed_string)
            .is_some_and(|style| CompositionStyle::parse(&style).is_some())
        {
            active.push(COMPOSITION_STYLE_ENV);
        }
        active
    }

    /// Loads one explicit configuration file, then applies environment overrides.
    /// Invalid or unreadable files fall back to defaults for compatibility with
    /// legacy callers; new interactive callers should use [`Self::try_load_from_path`].
    pub fn load_from_path(path: &Path) -> Self {
        Self::try_load_from_path(path)
            .ok()
            .flatten()
            .unwrap_or_else(|| {
                Self::default()
                    .with_env_overrides(env_lookup)
                    .expand_home(env_lookup)
            })
    }

    /// Loads the configuration file, then applies environment overrides.
    pub fn load() -> Self {
        config_path().map_or_else(
            || {
                Self::default()
                    .with_env_overrides(env_lookup)
                    .expand_home(env_lookup)
            },
            |path| Self::load_from_path(&path),
        )
    }

    /// Testable variant of [`KotohaConfig::load`]: `read` returns the contents
    /// of a configuration path, or `None` when the file does not exist.
    pub fn load_with(
        lookup: impl Fn(&str) -> Option<String>,
        mut read: impl FnMut(&Path) -> Option<String>,
    ) -> Self {
        let mut config = match config_path_with(&lookup) {
            Some(path) => match read(&path) {
                Some(contents) => Self::from_json(&contents).unwrap_or_default(),
                None => Self::default(),
            },
            None => Self::default(),
        };
        config = config.with_env_overrides(&lookup);
        config.expand_home(&lookup)
    }

    /// Saves to the platform configuration path, creating parent directories.
    pub fn save(&self) -> std::io::Result<()> {
        let path = config_path().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no platform configuration path is available",
            )
        })?;
        self.save_to(&path)
    }

    /// Writes pretty JSON atomically through a same-directory temporary file
    /// and rename. Unknown keys already present in a valid JSON object are
    /// preserved for forward compatibility. Windows falls back to a direct
    /// write when the target file cannot be replaced atomically.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut sanitized = self.clone();
        sanitized.sanitize();
        let serialized =
            serde_json::to_value(&sanitized).expect("configuration serialization is infallible");
        let json = match std::fs::read_to_string(path).ok().and_then(|contents| {
            serde_json::from_str::<serde_json::Value>(without_utf8_bom(&contents)).ok()
        }) {
            Some(serde_json::Value::Object(mut existing)) => {
                if let serde_json::Value::Object(known) = serialized {
                    for (key, value) in known {
                        existing.insert(key, value);
                    }
                }
                serde_json::to_string_pretty(&serde_json::Value::Object(existing))
                    .expect("configuration serialization is infallible")
            }
            _ => serde_json::to_string_pretty(&serialized)
                .expect("configuration serialization is infallible"),
        };
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(CONFIG_FILE);
        let unique = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary =
            path.with_file_name(format!(".{file_name}.tmp-{}-{unique}", std::process::id()));
        let write_result = (|| {
            let mut file = std::fs::File::create(&temporary)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            drop(file);
            #[cfg(unix)]
            if let Ok(metadata) = std::fs::metadata(path) {
                std::fs::set_permissions(&temporary, metadata.permissions())?;
            }
            Ok::<(), std::io::Error>(())
        })();
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temporary);
            return Err(error);
        }
        match std::fs::rename(&temporary, path) {
            Ok(()) => Ok(()),
            Err(rename_error) => {
                #[cfg(windows)]
                {
                    let direct_write = (|| {
                        let mut file = std::fs::File::create(path)?;
                        file.write_all(json.as_bytes())?;
                        file.sync_all()
                    })();
                    if direct_write.is_ok() {
                        let _ = std::fs::remove_file(&temporary);
                        return Ok(());
                    }
                }
                let _ = std::fs::remove_file(&temporary);
                Err(rename_error)
            }
        }
    }

    /// Returns one editable key as a plain scalar string. `None` is returned
    /// both for unknown keys and for optional paths that are unset.
    pub fn get_field(&self, key: &str) -> Option<String> {
        let value = match key {
            "composition_style" => self.composition_style.as_str().to_owned(),
            "romaji_numeric_punctuation" => self.romaji_numeric_punctuation.to_string(),
            "romaji_www_literal" => self.romaji_www_literal.to_string(),
            "romaji_mb_mp_n" => self.romaji_mb_mp_n.to_string(),
            "auto_english_mix" => self.auto_english_mix.to_string(),
            "hiragana_backspace" => self.hiragana_backspace.to_string(),
            "shift_space_fullwidth" => self.shift_space_fullwidth.to_string(),
            "auto_commit_on_candidate_pick" => self.auto_commit_on_candidate_pick.to_string(),
            "auto_commit_on_sentence_end" => self.auto_commit_on_sentence_end.to_string(),
            "auto_commit_on_focus_out" => self.auto_commit_on_focus_out.to_string(),
            "enable_predictions" => self.enable_predictions.to_string(),
            "enable_embedding_prediction" => self.enable_embedding_prediction.to_string(),
            "enable_tab_completion" => self.enable_tab_completion.to_string(),
            "enable_typo_correction" => self.enable_typo_correction.to_string(),
            "enable_datetime_candidates" => self.enable_datetime_candidates.to_string(),
            "enable_kototok_segmentation" => self.enable_kototok_segmentation.to_string(),
            "max_candidates" => self.max_candidates.to_string(),
            "enable_neural" => self.enable_neural.to_string(),
            "model_path" => self.model_path.as_ref()?.to_string_lossy().into_owned(),
            "prompt_format" => self.prompt_format.as_str().to_owned(),
            "ngl" => self.ngl.to_string(),
            "threads" => self.threads.to_string(),
            "neural_max_context_chars" => self.neural_max_context_chars.to_string(),
            "dict_path" => self.dict_path.as_ref()?.to_string_lossy().into_owned(),
            "user_dict_path" => self.user_dict_path.as_ref()?.to_string_lossy().into_owned(),
            "enable_seiyuu_aliases" => self.enable_seiyuu_aliases.to_string(),
            "enable_slang_conversions" => self.enable_slang_conversions.to_string(),
            "enable_otaku_correction" => self.enable_otaku_correction.to_string(),
            "enable_convenience_conversions" => self.enable_convenience_conversions.to_string(),
            "enable_ai_model_aliases" => self.enable_ai_model_aliases.to_string(),
            "auto_fetch_ai_models" => self.auto_fetch_ai_models.to_string(),
            "enable_history" => self.enable_history.to_string(),
            "enable_auto_learning" => self.enable_auto_learning.to_string(),
            "history_db_path" => self.history_db_path.clone()?,
            "enable_clipboard_rag" => self.enable_clipboard_rag.to_string(),
            "ui_theme" => self.ui_theme.as_str().to_owned(),
            _ => return None,
        };
        Some(value)
    }

    /// Sets one editable key from a CLI string, validating and clamping it.
    /// `null`, `none`, or an empty string clears optional paths.
    pub fn set_field(&mut self, key: &str, value: &str) -> Result<(), String> {
        fn bool_value(value: &str) -> Result<bool, String> {
            parse_bool(value).ok_or_else(|| format!("invalid boolean value {value:?}"))
        }
        fn usize_value(value: &str) -> Result<usize, String> {
            value
                .trim()
                .parse()
                .map_err(|_| format!("invalid unsigned integer value {value:?}"))
        }
        fn i32_value(value: &str) -> Result<i32, String> {
            value
                .trim()
                .parse()
                .map_err(|_| format!("invalid integer value {value:?}"))
        }
        fn optional_path(value: &str) -> Option<PathBuf> {
            let trimmed = value.trim();
            (trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("null")
                || trimmed.eq_ignore_ascii_case("none"))
            .then_some(())
            .map_or_else(|| Some(expand_tilde_with(trimmed, env_lookup)), |_| None)
        }
        fn optional_string(value: &str) -> Option<String> {
            let trimmed = value.trim();
            (trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("null")
                || trimmed.eq_ignore_ascii_case("none"))
            .then_some(())
            .map_or_else(|| Some(trimmed.to_owned()), |_| None)
        }

        if !Self::all_keys().contains(&key) {
            return Err(format!(
                "unknown config key {key:?}; expected one of: {}",
                Self::all_keys().join(", ")
            ));
        }
        match key {
            "composition_style" => {
                self.composition_style = CompositionStyle::parse(value)
                    .ok_or_else(|| format!("invalid composition style {value:?}"))?;
            }
            "romaji_numeric_punctuation" => self.romaji_numeric_punctuation = bool_value(value)?,
            "romaji_www_literal" => self.romaji_www_literal = bool_value(value)?,
            "romaji_mb_mp_n" => self.romaji_mb_mp_n = bool_value(value)?,
            "auto_english_mix" => self.auto_english_mix = bool_value(value)?,
            "hiragana_backspace" => self.hiragana_backspace = bool_value(value)?,
            "shift_space_fullwidth" => self.shift_space_fullwidth = bool_value(value)?,
            "auto_commit_on_candidate_pick" => {
                self.auto_commit_on_candidate_pick = bool_value(value)?;
            }
            "auto_commit_on_sentence_end" => {
                self.auto_commit_on_sentence_end = bool_value(value)?;
            }
            "auto_commit_on_focus_out" => self.auto_commit_on_focus_out = bool_value(value)?,
            "enable_predictions" => self.enable_predictions = bool_value(value)?,
            "enable_embedding_prediction" => self.enable_embedding_prediction = bool_value(value)?,
            "enable_tab_completion" => self.enable_tab_completion = bool_value(value)?,
            "enable_typo_correction" => self.enable_typo_correction = bool_value(value)?,
            "enable_datetime_candidates" => self.enable_datetime_candidates = bool_value(value)?,
            "enable_kototok_segmentation" => {
                self.enable_kototok_segmentation = bool_value(value)?;
            }
            "max_candidates" => self.max_candidates = usize_value(value)?,
            "enable_neural" => self.enable_neural = bool_value(value)?,
            "model_path" => self.model_path = optional_path(value),
            "prompt_format" => {
                self.prompt_format = PromptFormatSetting::parse(value)
                    .ok_or_else(|| format!("invalid prompt format {value:?}"))?;
            }
            "ngl" => self.ngl = i32_value(value)?,
            "threads" => self.threads = i32_value(value)?,
            "neural_max_context_chars" => self.neural_max_context_chars = usize_value(value)?,
            "dict_path" => self.dict_path = optional_path(value),
            "user_dict_path" => self.user_dict_path = optional_path(value),
            "enable_seiyuu_aliases" => self.enable_seiyuu_aliases = bool_value(value)?,
            "enable_slang_conversions" => self.enable_slang_conversions = bool_value(value)?,
            "enable_otaku_correction" => self.enable_otaku_correction = bool_value(value)?,
            "enable_convenience_conversions" => {
                self.enable_convenience_conversions = bool_value(value)?
            }
            "enable_ai_model_aliases" => self.enable_ai_model_aliases = bool_value(value)?,
            "auto_fetch_ai_models" => self.auto_fetch_ai_models = bool_value(value)?,
            "enable_history" => self.enable_history = bool_value(value)?,
            "enable_auto_learning" => self.enable_auto_learning = bool_value(value)?,
            "history_db_path" => self.history_db_path = optional_string(value),
            "enable_clipboard_rag" => self.enable_clipboard_rag = bool_value(value)?,
            "ui_theme" => {
                self.ui_theme = ThemeMode::parse(value)
                    .ok_or_else(|| format!("invalid theme mode {value:?}"))?;
            }
            _ => unreachable!("key membership checked above"),
        }
        self.sanitize();
        Ok(())
    }

    /// Resolved history database location. `None` keeps the history in RAM.
    pub fn history_path(&self, lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
        match self.history_db_path.as_deref() {
            Some(IN_MEMORY_HISTORY) => None,
            Some(path) => Some(expand_tilde_with(path, lookup)),
            None => data_dir_with(lookup).map(|dir| dir.join("history.db")),
        }
    }

    /// Model candidates in priority order, with user data before system data.
    pub fn model_candidates_with(&self, lookup: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
        let push_unique = |out: &mut Vec<PathBuf>, path: PathBuf| {
            if !out.contains(&path) {
                out.push(path);
            }
        };
        let mut base_dirs = Vec::new();
        if let Some(dir) = data_dir_with(&lookup) {
            push_unique(&mut base_dirs, dir);
        }
        let home = lookup("HOME")
            .and_then(trimmed_path)
            .or_else(|| lookup("USERPROFILE").and_then(trimmed_path));
        if cfg!(windows) {
            if let Some(dir) = lookup("APPDATA").and_then(trimmed_path) {
                push_unique(&mut base_dirs, dir.join("kotoha"));
            }
            if let Some(dir) = lookup("PROGRAMDATA").and_then(trimmed_path) {
                push_unique(&mut base_dirs, dir.join("kotoha"));
            }
            if let Some(dir) = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
            {
                push_unique(&mut base_dirs, dir);
            }
        } else if cfg!(target_os = "macos") {
            if let Some(home) = &home {
                push_unique(&mut base_dirs, home.join("Library/Caches/kotoha"));
            }
            push_unique(&mut base_dirs, PathBuf::from("/Library/Application Support/kotoha"));
            push_unique(&mut base_dirs, PathBuf::from("/usr/local/share/kotoha"));
        } else {
            if let Some(cache) = lookup("XDG_CACHE_HOME").and_then(trimmed_path) {
                push_unique(&mut base_dirs, cache.join("kotoha"));
            }
            if let Some(home) = &home {
                push_unique(&mut base_dirs, home.join(".local/share/kotoha"));
                push_unique(&mut base_dirs, home.join(".cache/kotoha"));
            }
            push_unique(&mut base_dirs, PathBuf::from("/usr/share/kotoha"));
            push_unique(&mut base_dirs, PathBuf::from("/usr/local/share/kotoha"));
            push_unique(&mut base_dirs, PathBuf::from("/opt/kotoha"));
        }
        let model_names = [
            "kotoha-ultra-90m-v1-Q8_0.gguf",
            "kotoha-ultra-90m-v1-Q4_K_M.gguf",
            "kotoha-ultra-310m-v1-s3-Q8_0.gguf",
            "kotoha-standard.gguf",
            "kotoha-lite.gguf",
        ];
        let mut candidates = Vec::new();
        for dir in base_dirs {
            for name in model_names {
                push_unique(&mut candidates, dir.join(name));
                push_unique(&mut candidates, dir.join("models").join(name));
            }
        }
        if let Some(home) = home {
            for name in model_names {
                push_unique(&mut candidates, home.join("models").join(name));
                if cfg!(windows) || !cfg!(target_os = "macos") {
                    push_unique(&mut candidates, home.join("Models").join(name));
                }
            }
        }
        candidates
    }

    /// Resolve an explicit model or discover an installed model.
    pub fn resolve_model_path(&self, lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
        self.model_path
            .clone()
            .or_else(|| Self::discover_model(self.model_candidates_with(lookup)))
    }

    fn discover_model(candidates: Vec<PathBuf>) -> Option<PathBuf> {
        if let Some(path) = candidates.iter().find(|p| p.is_file()) {
            return Some(path.clone());
        }
        let mut dirs = Vec::new();
        for candidate in candidates {
            if let Some(dir) = candidate.parent() {
                let dir = dir.to_path_buf();
                if !dirs.contains(&dir) {
                    dirs.push(dir);
                }
            }
        }
        for dir in dirs {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            let mut paths: Vec<_> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| {
                    path.extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                        && path.is_file()
                        && std::fs::File::open(path).is_ok()
                })
                .collect();
            paths.sort_by_key(|path| {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                (!name.starts_with("kotoha-"), name.into_owned())
            });
            if let Some(path) = paths.into_iter().next() {
                return Some(path);
            }
        }
        None
    }

    /// An explicit dictionary path or a dictionary beside the configuration file.
    pub fn user_dict_path(&self, lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
        self.user_dict_path
            .as_ref()
            .filter(|path| !path.as_os_str().is_empty())
            .map(|path| expand_tilde_with(path, &lookup))
            .or_else(|| {
                config_path_with(&lookup)
                    .map(|path| expand_tilde_with(path, &lookup).with_file_name("user_dict.json"))
            })
    }

    /// Dictionary candidates in priority order: explicit paths first, then the
    /// per-user data directory, then platform installation locations.
    pub fn dict_candidates_with(&self, lookup: impl Fn(&str) -> Option<String>) -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(4);
        if let Some(path) = self.dict_path.clone() {
            candidates.push(path);
        }
        if let Some(dir) = data_dir_with(&lookup) {
            candidates.push(dir.join(DICT_FILE));
        }
        if cfg!(windows) {
            if let Some(program_data) = lookup("PROGRAMDATA").and_then(trimmed_path) {
                candidates.push(program_data.join("kotoha").join(DICT_FILE));
            }
            if let Some(exe_dir) = std::env::current_exe()
                .ok()
                .and_then(|path| path.parent().map(Path::to_path_buf))
            {
                candidates.push(exe_dir.join(DICT_FILE));
            }
        } else if cfg!(target_os = "macos") {
            candidates.push(PathBuf::from(
                "/Library/Application Support/kotoha/mozc.kdict",
            ));
            candidates.push(PathBuf::from("/usr/local/share/kotoha/mozc.kdict"));
        } else {
            candidates.push(PathBuf::from("/usr/share/kotoha/mozc.kdict"));
            candidates.push(PathBuf::from("/usr/local/share/kotoha/mozc.kdict"));
        }
        candidates
    }

    /// Compatibility wrapper using the process environment.
    pub fn dict_candidates(&self) -> Vec<PathBuf> {
        self.dict_candidates_with(env_lookup)
    }

    /// Resolved dictionary path: the first candidate that exists, else the
    /// final platform fallback so callers can report a meaningful path.
    pub fn resolve_dict_path(&self, lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
        let candidates = self.dict_candidates_with(&lookup);
        candidates
            .iter()
            .find(|path| path.is_file())
            .cloned()
            .or_else(|| candidates.last().cloned())
            .unwrap_or_else(|| PathBuf::from(DICT_FILE))
    }

    /// Clamps numeric ranges and rejects impossible scheduler values by
    /// restoring safe defaults.
    pub fn sanitize(&mut self) {
        self.max_candidates = self.max_candidates.clamp(3, 18);
        self.neural_max_context_chars = self.neural_max_context_chars.min(128);
        if self.ngl < 0 {
            self.ngl = Self::default().ngl;
        }
        if self.threads < 1 {
            self.threads = Self::default().threads;
        }
        if self
            .model_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            self.model_path = None;
        }
        if self
            .dict_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            self.dict_path = None;
        }
        if self
            .user_dict_path
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            self.user_dict_path = None;
        }
        if self
            .history_db_path
            .as_ref()
            .is_some_and(|path| path.trim().is_empty())
        {
            self.history_db_path = None;
        }
    }

    /// Expands a leading `~` in path fields against `HOME` or `USERPROFILE`.
    pub fn expand_home(mut self, lookup: impl Fn(&str) -> Option<String>) -> Self {
        self.dict_path = self.dict_path.map(|path| expand_tilde_with(path, &lookup));
        self.model_path = self.model_path.map(|path| expand_tilde_with(path, &lookup));
        self.user_dict_path = self
            .user_dict_path
            .map(|path| expand_tilde_with(path, &lookup));
        self.history_db_path = self.history_db_path.map(|path| {
            if path == IN_MEMORY_HISTORY {
                path
            } else {
                expand_tilde_with(PathBuf::from(path), &lookup)
                    .to_string_lossy()
                    .into_owned()
            }
        });
        self
    }
}

/// Process environment lookup used by the convenience functions.
pub fn env_lookup(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

/// Platform configuration path with `KOTOHA_CONFIG_PATH` taking precedence.
pub fn config_path() -> Option<PathBuf> {
    config_path_with(env_lookup)
}

/// Platform configuration path using an injectable environment lookup.
pub fn config_path_with(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(explicit) = lookup(CONFIG_PATH_ENV).and_then(trimmed_path) {
        return Some(explicit);
    }
    if cfg!(windows) {
        if let Some(app_data) = lookup("APPDATA").and_then(trimmed_path) {
            return Some(app_data.join("kotoha").join(CONFIG_FILE));
        }
        return lookup("USERPROFILE")
            .and_then(trimmed_path)
            .map(|home| home.join(".config").join("kotoha").join(CONFIG_FILE));
    }
    if cfg!(target_os = "macos") {
        return lookup("HOME").and_then(trimmed_path).map(|home| {
            home.join("Library")
                .join("Application Support")
                .join("kotoha")
                .join(CONFIG_FILE)
        });
    }
    let base = lookup("XDG_CONFIG_HOME")
        .and_then(trimmed_path)
        .or_else(|| {
            lookup("HOME")
                .and_then(trimmed_path)
                .map(|home| home.join(".config"))
        })?;
    Some(base.join("kotoha").join(CONFIG_FILE))
}

/// Platform data directory using the process environment.
pub fn data_dir() -> Option<PathBuf> {
    data_dir_with(env_lookup)
}

/// Platform data directory using an injectable environment lookup.
pub fn data_dir_with(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if cfg!(windows) {
        if let Some(local) = lookup("LOCALAPPDATA").and_then(trimmed_path) {
            return Some(local.join("kotoha"));
        }
        return lookup("APPDATA")
            .and_then(trimmed_path)
            .map(|dir| dir.join("kotoha"));
    }
    if cfg!(target_os = "macos") {
        return lookup("HOME").and_then(trimmed_path).map(|home| {
            home.join("Library")
                .join("Application Support")
                .join("kotoha")
        });
    }
    lookup("XDG_DATA_HOME")
        .and_then(trimmed_path)
        .or_else(|| {
            lookup("HOME")
                .and_then(trimmed_path)
                .map(|home| home.join(".local").join("share"))
        })
        .map(|base| base.join("kotoha"))
}

/// Platform cache file for the public AI model catalog, falling back to the data directory.
pub fn ai_models_cache_path(lookup: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let cache_base = if cfg!(windows) {
        lookup("LOCALAPPDATA").and_then(trimmed_path)
    } else if cfg!(target_os = "macos") {
        lookup("HOME")
            .and_then(trimmed_path)
            .map(|home| home.join("Library").join("Caches"))
    } else {
        lookup("XDG_CACHE_HOME").and_then(trimmed_path).or_else(|| {
            lookup("HOME")
                .and_then(trimmed_path)
                .map(|home| home.join(".cache"))
        })
    };
    cache_base
        .map(|base| base.join("kotoha"))
        .or_else(|| data_dir_with(lookup))
        .map(|dir| dir.join("latest_models.json"))
}

/// Expands `~`, `~/`, and `~\` against `HOME` or `USERPROFILE` using the
/// process environment. Other paths are returned unchanged.
pub fn expand_tilde(path: impl AsRef<Path>) -> PathBuf {
    expand_tilde_with(path, env_lookup)
}

/// Injectable variant of [`expand_tilde`].
pub fn expand_tilde_with(
    path: impl AsRef<Path>,
    lookup: impl Fn(&str) -> Option<String>,
) -> PathBuf {
    let path = path.as_ref();
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    let Some(rest) = text.strip_prefix('~') else {
        return path.to_path_buf();
    };
    if !rest.is_empty() && !rest.starts_with('/') && !rest.starts_with('\\') {
        return path.to_path_buf();
    }
    let Some(home) = lookup("HOME")
        .and_then(trimmed_path)
        .or_else(|| lookup("USERPROFILE").and_then(trimmed_path))
    else {
        return path.to_path_buf();
    };
    let rest = rest.trim_start_matches(['/', '\\']);
    if rest.is_empty() {
        home
    } else {
        home.join(rest)
    }
}

fn without_utf8_bom(json: &str) -> &str {
    json.strip_prefix('\u{feff}').unwrap_or(json)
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

fn parse_bool(value: &str) -> Option<bool> {
    let value = value.trim();
    if truthy(value) || value.eq_ignore_ascii_case("on") {
        Some(true)
    } else if value == "0"
        || value.eq_ignore_ascii_case("false")
        || value.eq_ignore_ascii_case("no")
        || value.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        None
    }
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
    fn discovers_models_and_honours_explicit_path() {
        let root = std::env::temp_dir().join(format!("kotoha-model-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let data = if cfg!(target_os = "macos") {
            root.join("Library/Application Support/kotoha")
        } else {
            root.join("kotoha")
        };
        std::fs::create_dir_all(data.join("models")).unwrap();
        let lookup = |key: &str| match key {
            "HOME" | "XDG_DATA_HOME" | "LOCALAPPDATA" => Some(root.to_string_lossy().into_owned()),
            _ => None,
        };
        let mut config = KotohaConfig::default();
        let explicit = root.join("missing.gguf");
        config.model_path = Some(explicit.clone());
        assert_eq!(config.resolve_model_path(lookup), Some(explicit));
        config.model_path = None;
        // Keep system-wide installations out of the fallback checks.
        let mut candidates = config.model_candidates_with(lookup);
        candidates.retain(|path| path.starts_with(&data));
        assert_eq!(KotohaConfig::discover_model(candidates.clone()), None);
        let models = [
            data.join("models/kotoha-ultra-90m-v1-Q8_0.gguf"),
            data.join("kotoha-ultra-90m-v1-Q4_K_M.gguf"),
            data.join("kotoha-ultra-310m-v1-s3-Q8_0.gguf"),
            data.join("models/kotoha-standard.gguf"),
            data.join("kotoha-lite.gguf"),
        ];
        for model in &models {
            std::fs::write(model, b"").unwrap();
        }
        for model in models {
            assert_eq!(config.resolve_model_path(lookup).as_ref(), Some(&model));
            std::fs::remove_file(model).unwrap();
        }
        let fallback = data.join("kotoha-ultra-custom.gguf");
        std::fs::write(data.join("aaa.gguf"), b"").unwrap();
        std::fs::write(&fallback, b"").unwrap();
        assert_eq!(KotohaConfig::discover_model(candidates), Some(fallback));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn empty_configuration_uses_documented_defaults() {
        let config = KotohaConfig::from_json("{}").expect("empty object is valid");
        assert_eq!(config, KotohaConfig::default());
        assert_eq!(config.max_candidates, 9);
        assert_eq!(config.neural_max_context_chars, 48);
        assert_eq!(config.ui_theme, ThemeMode::Light);
        assert!(config.romaji_numeric_punctuation);
        assert!(config.auto_commit_on_candidate_pick);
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
                "composition_style": "live",
                "romaji_numeric_punctuation": false,
                "auto_commit_on_focus_out": false,
                "enable_predictions": false,
                "enable_datetime_candidates": false,
                "enable_kototok_segmentation": false,
                "max_candidates": 12,
                "neural_max_context_chars": 96,
                "enable_history": false,
                "ui_theme": "dark"
            }"#,
        )
        .expect("valid configuration");
        assert_eq!(
            config.dict_path,
            Some(PathBuf::from("/opt/kotoha/mozc.kdict"))
        );
        assert_eq!(config.prompt_format, PromptFormatSetting::KotohaV1);
        assert!(!config.romaji_numeric_punctuation);
        assert!(!config.auto_commit_on_focus_out);
        assert!(!config.enable_predictions);
        assert!(!config.enable_datetime_candidates);
        assert!(!config.enable_kototok_segmentation);
        assert_eq!(config.max_candidates, 12);
        assert_eq!(config.neural_max_context_chars, 96);
        assert!(!config.enable_history);
        assert_eq!(config.ui_theme, ThemeMode::Dark);
    }

    #[test]
    fn unknown_enum_spellings_fall_back_without_discarding_other_fields() {
        let config = KotohaConfig::from_json(
            r#"{"prompt_format": "unknown", "composition_style": "unknown", "ui_theme": "unknown", "threads": 8}"#,
        )
        .expect("enum fallbacks remain valid");
        assert_eq!(config.prompt_format, PromptFormatSetting::Auto);
        assert_eq!(config.composition_style, CompositionStyle::Live);
        assert_eq!(config.ui_theme, ThemeMode::Light);
        assert_eq!(config.threads, 8);
    }

    #[test]
    fn numeric_values_are_clamped_or_reset() {
        let config = KotohaConfig::from_json(
            r#"{"ngl": -5, "threads": 0, "max_candidates": 99, "neural_max_context_chars": 999}"#,
        )
        .expect("valid configuration");
        assert_eq!(config.ngl, 99);
        assert_eq!(config.threads, 4);
        assert_eq!(config.max_candidates, 18);
        assert_eq!(config.neural_max_context_chars, 128);
    }

    #[test]
    fn env_overrides_win_over_file_values() {
        let document = r#"{"ngl": 12, "threads": 2, "model_path": "/models/zenz.gguf"}"#;
        let overridden = KotohaConfig::load_with(
            env(&[
                ("HOME", "/test/user"),
                (NGL_ENV, "3"),
                (THREADS_ENV, "6"),
                (MODEL_PATH_ENV, " /models/env.gguf "),
                (CLIPBOARD_ENV, "true"),
                (HISTORY_DB_ENV, "/tmp/env.db"),
                (COMPOSITION_STYLE_ENV, "live"),
            ]),
            |_| Some(document.to_owned()),
        );
        assert_eq!(overridden.ngl, 3);
        assert_eq!(overridden.threads, 6);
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
                ("HOME", "/test/user"),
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
    fn invalid_configuration_json_degrades_to_defaults() {
        let config = KotohaConfig::load_with(env(&[("HOME", "/test/user")]), |_| {
            Some("{ not json".to_owned())
        });
        assert_eq!(config, KotohaConfig::default());
    }

    #[test]
    fn prompt_format_auto_detects_checkpoints() {
        assert_eq!(
            PromptFormatSetting::Auto
                .resolve_auto(Some(Path::new("/models/kotoha-ultra-310m-v1-Q8_0.gguf"))),
            PromptFormatSetting::KotohaZenz
        );
        assert_eq!(
            PromptFormatSetting::Auto
                .resolve_auto(Some(Path::new("/models/kotoha-lfm2-350m-Q4_K_M.gguf"))),
            PromptFormatSetting::KotohaV1
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve_auto(Some(Path::new("/models/zenz-v3.gguf"))),
            PromptFormatSetting::ZenzV3
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve_auto(None),
            PromptFormatSetting::ZenzV3
        );
    }

    #[test]
    fn linux_paths_follow_xdg_and_tilde_is_expanded() {
        if cfg!(windows) || cfg!(target_os = "macos") {
            return;
        }
        assert_eq!(
            config_path_with(env(&[
                ("HOME", "/test/user"),
                ("XDG_CONFIG_HOME", "/var/config"),
            ])),
            Some(PathBuf::from("/var/config/kotoha/config.json"))
        );
        assert_eq!(
            data_dir_with(env(&[("HOME", "/test/user")])),
            Some(PathBuf::from("/test/user/.local/share/kotoha"))
        );
        assert_eq!(
            expand_tilde_with("~/models/x.gguf", env(&[("HOME", "/test/user")])),
            PathBuf::from("/test/user/models/x.gguf")
        );
        assert_eq!(
            expand_tilde_with("~\\models\\x.gguf", env(&[("USERPROFILE", "/test/user")])),
            PathBuf::from("/test/user/models\\x.gguf")
        );
    }

    #[test]
    fn dictionary_candidates_follow_config_user_then_system() {
        let env_config = KotohaConfig::from_lookup(env(&[
            ("HOME", "/test/user"),
            (DICT_PATH_ENV, "/opt/kotoha/explicit.kdict"),
        ]));
        assert_eq!(
            env_config.dict_candidates_with(env(&[("HOME", "/test/user")]))[0],
            PathBuf::from("/opt/kotoha/explicit.kdict")
        );

        let file_config = KotohaConfig::from_json(r#"{"dict_path": "/etc/kotoha/mozc.kdict"}"#)
            .expect("valid configuration");
        let candidates = file_config.dict_candidates_with(env(&[("HOME", "/test/user")]));
        assert_eq!(candidates[0], PathBuf::from("/etc/kotoha/mozc.kdict"));
        if !cfg!(windows) && !cfg!(target_os = "macos") {
            assert_eq!(
                candidates[1],
                PathBuf::from("/test/user/.local/share/kotoha/mozc.kdict")
            );
            assert_eq!(candidates[2], PathBuf::from("/usr/share/kotoha/mozc.kdict"));
        }
    }

    #[test]
    fn missing_configuration_file_keeps_defaults() {
        let config = KotohaConfig::load_with(env(&[("XDG_CONFIG_HOME", "/var/config")]), |_| None);
        assert_eq!(config, KotohaConfig::default());
    }

    #[test]
    fn history_path_honours_env_xdg_memory_and_defaults() {
        let config = KotohaConfig::from_lookup(env(&[("HOME", "/test/user")]));
        if !cfg!(windows) && !cfg!(target_os = "macos") {
            assert_eq!(
                config.history_path(env(&[("HOME", "/test/user")])),
                Some(PathBuf::from("/test/user/.local/share/kotoha/history.db"))
            );
        }

        let memory = KotohaConfig::from_lookup(env(&[(HISTORY_DB_ENV, IN_MEMORY_HISTORY)]));
        assert_eq!(memory.history_path(env(&[])), None);

        let explicit = KotohaConfig::from_lookup(env(&[(HISTORY_DB_ENV, " /tmp/custom.db ")]));
        assert_eq!(
            explicit.history_path(env(&[])),
            Some(PathBuf::from("/tmp/custom.db"))
        );

        let xdg = KotohaConfig::from_lookup(env(&[("XDG_DATA_HOME", "/var/data")]));
        if !cfg!(windows) && !cfg!(target_os = "macos") {
            assert_eq!(
                xdg.history_path(env(&[("XDG_DATA_HOME", "/var/data")])),
                Some(PathBuf::from("/var/data/kotoha/history.db"))
            );
        }
        assert_eq!(KotohaConfig::default().history_path(env(&[])), None);
    }

    #[test]
    fn prompt_format_explicit_settings_win_and_aliases_parse() {
        assert_eq!(
            PromptFormatSetting::ZenzV3.resolve_auto(Some(Path::new("kotoha.gguf"))),
            PromptFormatSetting::ZenzV3
        );
        assert_eq!(
            PromptFormatSetting::KotohaZenz.resolve_auto(Some(Path::new("zenz.gguf"))),
            PromptFormatSetting::KotohaZenz
        );
        assert_eq!(
            PromptFormatSetting::parse("kotoha-zenz"),
            Some(PromptFormatSetting::KotohaZenz)
        );
        assert_eq!(
            PromptFormatSetting::Auto.resolve_auto(Some(Path::new("/models/LFM2-1.2B.gguf"))),
            PromptFormatSetting::KotohaV1
        );
    }

    #[test]
    fn loaded_paths_expand_leading_tilde_except_memory_sentinel() {
        let config = KotohaConfig::load_with(
            env(&[
                ("HOME", "/test/user"),
                (CONFIG_PATH_ENV, "/test/config.json"),
            ]),
            |_| {
                Some(
                    r#"{"model_path": "~/models/kotoha.gguf",
                    "dict_path": "~/kotoha/mozc.kdict",
                    "history_db_path": "~/kotoha/history.db"}"#
                        .to_owned(),
                )
            },
        );
        assert_eq!(
            config.model_path,
            Some(PathBuf::from("/test/user").join("models/kotoha.gguf"))
        );
        assert_eq!(
            config.dict_path,
            Some(PathBuf::from("/test/user").join("kotoha/mozc.kdict"))
        );
        assert_eq!(
            config.history_db_path.as_deref(),
            Some(
                PathBuf::from("/test/user")
                    .join("kotoha/history.db")
                    .to_string_lossy()
                    .as_ref()
            )
        );

        let memory = KotohaConfig::load_with(
            env(&[
                ("HOME", "/test/user"),
                (CONFIG_PATH_ENV, "/test/config.json"),
            ]),
            |_| Some(r#"{"history_db_path": ":memory:"}"#.to_owned()),
        );
        assert_eq!(memory.history_db_path.as_deref(), Some(IN_MEMORY_HISTORY));
    }

    #[test]
    fn invalid_numeric_env_values_are_ignored_or_clamped() {
        let config = KotohaConfig::from_lookup(env(&[(NGL_ENV, "nope"), (THREADS_ENV, "0")]));
        assert_eq!(config.ngl, 99);
        assert_eq!(config.threads, 1);
    }

    #[test]
    fn sentence_end_auto_commit_defaults_on() {
        assert!(KotohaConfig::default().auto_commit_on_sentence_end);
        assert!(
            KotohaConfig::from_json("{}")
                .unwrap()
                .auto_commit_on_sentence_end
        );
        assert!(
            !KotohaConfig::from_json(r#"{"auto_commit_on_sentence_end":false}"#)
                .unwrap()
                .auto_commit_on_sentence_end
        );
    }

    #[test]
    fn get_set_roundtrip_validates_keys_and_values() {
        let mut config = KotohaConfig::default();
        assert!(KotohaConfig::all_keys().contains(&"max_candidates"));
        config.set_field("max_candidates", "99").expect("valid key");
        assert_eq!(config.get_field("max_candidates").as_deref(), Some("18"));
        config
            .set_field("romaji_www_literal", "false")
            .expect("valid bool");
        assert_eq!(
            config.get_field("romaji_www_literal").as_deref(),
            Some("false")
        );
        config.set_field("ui_theme", "dark").expect("valid theme");
        assert_eq!(config.get_field("ui_theme").as_deref(), Some("dark"));
        config
            .set_field("model_path", "~/m.gguf")
            .expect("valid path");
        assert!(config.model_path.is_some());
        assert!(config.set_field("does_not_exist", "1").is_err());
        assert!(config.set_field("enable_predictions", "perhaps").is_err());
    }

    #[test]
    fn packaging_example_loads_with_all_defaults() {
        let example = include_str!("../../../packaging/config.json.example");
        assert_eq!(
            KotohaConfig::from_json(example).unwrap(),
            KotohaConfig::default()
        );
    }

    #[test]
    fn windows_packaging_example_discovers_the_installed_dictionary() {
        let example = include_str!("../../../packaging/windows/config.json.example");
        let config = KotohaConfig::from_json(example).expect("Windows example parses");
        assert_eq!(config.dict_path, None);
        assert!(!config.enable_neural);
    }

    #[test]
    fn new_dictionary_and_prediction_settings_roundtrip() {
        let mut config = KotohaConfig::from_json("{}").unwrap();
        for key in ["enable_typo_correction", "enable_auto_learning"] {
            assert_eq!(config.get_field(key).as_deref(), Some("true"));
            config.set_field(key, "false").unwrap();
            assert_eq!(config.get_field(key).as_deref(), Some("false"));
        }
        for key in [
            "enable_predictions",
            "enable_embedding_prediction",
            "enable_tab_completion",
            "enable_datetime_candidates",
            "enable_convenience_conversions",
            "enable_seiyuu_aliases",
            "enable_slang_conversions",
            "enable_otaku_correction",
            "enable_ai_model_aliases",
            "auto_fetch_ai_models",
        ] {
            assert_eq!(config.get_field(key).as_deref(), Some("false"));
            config.set_field(key, "true").unwrap();
            assert_eq!(config.get_field(key).as_deref(), Some("true"));
        }
        let lookup = env(&[
            ("HOME", "/test/user"),
            (CONFIG_PATH_ENV, "~/custom/config.json"),
        ]);
        assert_eq!(
            config.user_dict_path(&lookup),
            Some(PathBuf::from("/test/user/custom/user_dict.json"))
        );
        config.user_dict_path = Some("~/my_dict.json".into());
        let mut config = config.expand_home(lookup);
        assert_eq!(
            config.get_field("user_dict_path").as_deref(),
            Some(
                PathBuf::from("/test/user")
                    .join("my_dict.json")
                    .to_string_lossy()
                    .as_ref()
            )
        );
        assert_eq!(
            KotohaConfig::from_json(&config.to_pretty_json()).unwrap(),
            config
        );
        config.set_field("user_dict_path", "none").unwrap();
        assert_eq!(config.get_field("user_dict_path"), None);
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    #[test]
    fn model_cache_prefers_xdg_cache_then_home_then_xdg_data() {
        let lookup = env(&[("XDG_CACHE_HOME", "/cache"), ("HOME", "/test/user")]);
        assert_eq!(
            ai_models_cache_path(lookup),
            Some("/cache/kotoha/latest_models.json".into())
        );
        assert_eq!(
            ai_models_cache_path(env(&[("HOME", "/test/user")])),
            Some("/test/user/.cache/kotoha/latest_models.json".into())
        );
        assert_eq!(
            ai_models_cache_path(env(&[("XDG_DATA_HOME", "/data")])),
            Some("/data/kotoha/latest_models.json".into())
        );
    }

    #[test]
    fn save_to_creates_parent_and_roundtrips_json() {
        let root = std::env::temp_dir().join(format!("kotoha-config-test-{}", std::process::id()));
        let path = root.join("nested").join("config.json");
        let mut config = KotohaConfig::default();
        config.set_field("max_candidates", "7").expect("valid key");
        config.save_to(&path).expect("save");
        let loaded =
            KotohaConfig::from_json(&std::fs::read_to_string(&path).expect("read")).expect("parse");
        assert_eq!(loaded.max_candidates, 7);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn utf8_bom_loads_and_save_writes_bom_free_json() {
        let root = std::env::temp_dir().join(format!("kotoha-config-bom-{}", std::process::id()));
        let path = root.join("config.json");
        std::fs::create_dir_all(&root).expect("create fixture");
        std::fs::write(
            &path,
            "\u{feff}{\"max_candidates\": 7, \"future_option\": 42}",
        )
        .expect("write BOM fixture");

        let mut config = KotohaConfig::try_load_from_path(&path)
            .expect("BOM JSON loads")
            .expect("file exists");
        assert_eq!(config.max_candidates, 7);
        config.romaji_www_literal = false;
        config.save_to(&path).expect("save");

        let bytes = std::fs::read(&path).expect("read saved bytes");
        assert!(!bytes.starts_with(&[0xef, 0xbb, 0xbf]));
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("parse saved JSON");
        assert_eq!(json["future_option"], 42);
        assert_eq!(json["romaji_www_literal"], false);
        assert_eq!(json["max_candidates"], 7);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn try_load_from_path_distinguishes_missing_corrupt_and_valid_files() {
        let root =
            std::env::temp_dir().join(format!("kotoha-config-try-load-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let missing = root.join("missing.json");
        assert_eq!(
            KotohaConfig::try_load_from_path(&missing).expect("missing is not an error"),
            None
        );

        let corrupt = root.join("corrupt.json");
        std::fs::write(&corrupt, "{ half-written").expect("write corrupt fixture");
        assert!(KotohaConfig::try_load_from_path(&corrupt).is_err());

        let valid = root.join("valid.json");
        std::fs::write(&valid, r#"{"max_candidates": 7}"#).expect("write valid fixture");
        let loaded = KotohaConfig::try_load_from_path(&valid)
            .expect("valid JSON loads")
            .expect("file exists");
        assert_eq!(loaded.max_candidates, 7);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn save_to_preserves_unknown_forward_compatible_keys() {
        let root =
            std::env::temp_dir().join(format!("kotoha-config-unknown-keys-{}", std::process::id()));
        let path = root.join("config.json");
        std::fs::create_dir_all(&root).expect("create fixture");
        std::fs::write(
            &path,
            r#"{
                "future_option": 42,
                "max_candidates": 5
            }"#,
        )
        .expect("write fixture");

        let mut config = KotohaConfig::load_from_path(&path);
        config.romaji_www_literal = false;
        config.save_to(&path).expect("save");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("parse");
        assert_eq!(json["future_option"], 42);
        assert_eq!(json["romaji_www_literal"], false);
        assert_eq!(json["max_candidates"], 5);
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn save_to_preserves_existing_unix_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root =
            std::env::temp_dir().join(format!("kotoha-config-permissions-{}", std::process::id()));
        let path = root.join("config.json");
        std::fs::create_dir_all(&root).expect("create fixture");
        std::fs::write(&path, "{}").expect("write fixture");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .expect("set fixture permissions");

        KotohaConfig::default().save_to(&path).expect("save");
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn model_candidates_cover_direct_and_models_subdirs() {
        if cfg!(windows) || cfg!(target_os = "macos") {
            return;
        }
        let lookup = env(&[
            ("HOME", "/test/home"),
            ("XDG_DATA_HOME", "/test/xdg-data"),
            ("XDG_CACHE_HOME", "/test/xdg-cache"),
        ]);
        let candidates = KotohaConfig::default().model_candidates_with(lookup);
        let parents: Vec<_> = candidates
            .iter()
            .filter_map(|p| p.parent().map(Path::to_path_buf))
            .collect();
        for expected in [
            "/test/xdg-data/kotoha",
            "/test/xdg-data/kotoha/models",
            "/test/home/.local/share/kotoha",
            "/test/home/.local/share/kotoha/models",
            "/test/xdg-cache/kotoha",
            "/test/xdg-cache/kotoha/models",
            "/test/home/.cache/kotoha",
            "/test/home/.cache/kotoha/models",
            "/usr/share/kotoha",
            "/usr/share/kotoha/models",
            "/usr/local/share/kotoha",
            "/usr/local/share/kotoha/models",
            "/opt/kotoha",
            "/opt/kotoha/models",
            "/test/home/models",
        ] {
            assert!(
                parents.contains(&PathBuf::from(expected)),
                "missing candidate dir: {expected}"
            );
        }
    }

    #[test]
    fn dict_candidates_include_usr_local_share() {
        if cfg!(windows) {
            return;
        }
        let candidates = KotohaConfig::default().dict_candidates_with(env(&[("HOME", "/test/u")]));
        assert!(candidates.contains(&PathBuf::from("/usr/local/share/kotoha/mozc.kdict")));
    }

    #[test]
    fn history_path_expands_tilde() {
        let mut config = KotohaConfig::default();
        config.history_db_path = Some("~/custom/history.db".to_owned());
        assert_eq!(
            config.history_path(env(&[("HOME", "/test/user")])),
            Some(PathBuf::from("/test/user/custom/history.db"))
        );
    }

    #[test]
    fn active_env_override_keys_reports_valid_overrides() {
        let keys = KotohaConfig::active_env_override_keys(env(&[
            (NGL_ENV, "0"),
            (THREADS_ENV, "bad"),
            (MODEL_PATH_ENV, "/m.gguf"),
            (COMPOSITION_STYLE_ENV, "mozc"),
        ]));
        assert_eq!(keys, vec![MODEL_PATH_ENV, NGL_ENV, COMPOSITION_STYLE_ENV]);
    }

    #[test]
    fn try_load_file_from_path_ignores_env_overrides() {
        let root =
            std::env::temp_dir().join(format!("kotoha-config-no-env-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let path = root.join("config.json");
        std::fs::write(&path, r#"{"ngl": 12, "max_candidates": 11}"#).expect("write fixture");

        let loaded = KotohaConfig::try_load_file_from_path(&path)
            .expect("loads")
            .expect("exists");
        assert_eq!(loaded.ngl, 12);
        assert_eq!(loaded.max_candidates, 11);
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn discover_model_follows_gguf_symlinks() {
        let root =
            std::env::temp_dir().join(format!("kotoha-config-symlink-{}", std::process::id()));
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).expect("create fixture");
        let target = root.join("real-model.bin");
        std::fs::write(&target, b"gguf").expect("write target");
        let link = dir.join("kotoha-linked.gguf");
        std::os::unix::fs::symlink(&target, &link).expect("create symlink");

        let found = KotohaConfig::discover_model(vec![dir.join("missing.gguf")]);
        assert_eq!(found, Some(link));
        let _ = std::fs::remove_dir_all(root);
    }
}
