//! Adapters from the shared configuration crate to FFI session state.

use std::path::Path;
use std::time::SystemTime;

use kotoha_config::{KotohaConfig, PromptFormatSetting};
use kotoha_core::{RomajiOptions, SessionOptions};

use crate::PromptFormat;

pub(crate) fn resolve_prompt_format(
    setting: PromptFormatSetting,
    model_path: Option<&Path>,
) -> PromptFormat {
    match setting.resolve_auto(model_path) {
        PromptFormatSetting::KotohaV1 => PromptFormat::KotohaV1,
        PromptFormatSetting::KotohaZenz => PromptFormat::KotohaZenz,
        PromptFormatSetting::ZenzV3 | PromptFormatSetting::Auto => PromptFormat::ZenzV3,
    }
}

pub(crate) fn romaji_options_from_config(config: &KotohaConfig) -> RomajiOptions {
    RomajiOptions {
        numeric_punctuation: config.romaji_numeric_punctuation,
        www_literal: config.romaji_www_literal,
        mb_mp_n: config.romaji_mb_mp_n,
        auto_english_mix: config.auto_english_mix,
    }
}

pub(crate) fn session_options_from_config(config: &KotohaConfig) -> SessionOptions {
    SessionOptions {
        romaji: romaji_options_from_config(config),
        hiragana_backspace: config.hiragana_backspace,
        enable_kototok_segmentation: config.enable_kototok_segmentation,
        enable_typo_correction: config.enable_typo_correction,
        enable_embedding_prediction: config.enable_embedding_prediction,
    }
}

pub(crate) fn config_file_fingerprint(path: &Path) -> Option<(SystemTime, u64)> {
    std::fs::metadata(path).ok().and_then(|metadata| {
        metadata
            .modified()
            .ok()
            .map(|mtime| (mtime, metadata.len()))
    })
}
