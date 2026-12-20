use std::path::Path;

use kotoha_core::hira_to_kata;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptFormat {
    #[default]
    ZenzV3,
    KotohaZenz,
    KotohaV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptInput<'a> {
    pub reading: &'a str,
    pub context: &'a str,
    pub app_domain: &'a str,
    pub rag: &'a str,
}

impl<'a> PromptInput<'a> {
    pub fn new(reading: &'a str, context: &'a str) -> Self {
        Self {
            reading,
            context,
            app_domain: "",
            rag: "",
        }
    }

    pub fn with_metadata(mut self, app_domain: &'a str, rag: &'a str) -> Self {
        self.app_domain = app_domain;
        self.rag = rag;
        self
    }
}

impl PromptFormat {
    pub fn detect_from_path(path: &Path) -> Self {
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

    pub fn adds_bos(self) -> bool {
        matches!(self, Self::KotohaV1)
    }

    pub fn render(&self, input: PromptInput<'_>) -> String {
        match self {
            Self::ZenzV3 => {
                let reading = reading_to_katakana(input.reading);
                format!("\u{EE02}{}\u{EE00}{reading}\u{EE01}", input.context)
            }
            Self::KotohaZenz => {
                let mut meta_parts = Vec::new();
                if !input.app_domain.is_empty() && input.app_domain != "generic" {
                    meta_parts.push(format!("app={}", input.app_domain));
                }
                if !input.rag.is_empty() {
                    meta_parts.push(format!("rag={}", input.rag));
                }
                let reading = reading_to_katakana(input.reading);
                if !meta_parts.is_empty() {
                    format!(
                        "\u{EE03}{}\u{EE02}{}\u{EE00}{reading}\u{EE01}",
                        meta_parts.join(";"),
                        input.context
                    )
                } else {
                    format!("\u{EE02}{}\u{EE00}{reading}\u{EE01}", input.context)
                }
            }
            Self::KotohaV1 => {
                let domain = if input.app_domain.is_empty() {
                    "generic"
                } else {
                    input.app_domain
                };
                let mut prompt = format!("<app:{domain}>");
                if !input.rag.is_empty() {
                    prompt.push_str("<rag:");
                    prompt.push_str(input.rag);
                    prompt.push('>');
                }
                prompt.push_str("<ctx>");
                prompt.push_str(input.context);
                prompt.push_str("<in>");
                let reading = reading_to_katakana(input.reading);
                prompt.push_str(&reading);
                prompt.push_str("<out>");
                prompt
            }
        }
    }

    pub fn stop_strings(&self) -> &'static [&'static str] {
        match self {
            Self::ZenzV3 => &["\u{EE00}", "\u{EE01}", "\u{EE02}", "\n", "</s>", "<s>"],
            Self::KotohaZenz => &[
                "\u{EE00}", "\u{EE01}", "\u{EE02}", "\u{EE03}", "\n", "</s>", "<s>",
            ],
            Self::KotohaV1 => &[
                "<|end_of_text|>",
                "<|im_end|>",
                "\n",
                "<app:",
                "<rag:",
                "<ctx>",
                "<in>",
                "<out>",
                "</app>",
                "</rag>",
                "</ctx>",
                "</in>",
                "</out>",
                "<br>",
                "<br/>",
                "<br />",
            ],
        }
    }

    pub(crate) fn truncate_at_stop(self, text: &mut String) -> bool {
        if let Some(index) = self
            .stop_strings()
            .iter()
            .filter_map(|stop| text.find(stop))
            .min()
        {
            text.truncate(index);
            true
        } else {
            false
        }
    }
}

/// Converts the hiragana reading used by the lattice into the katakana form
/// expected by Zenz while leaving ASCII, punctuation, and symbols untouched.
pub fn reading_to_katakana(reading: &str) -> String {
    hira_to_kata(reading)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zenz_v3_prompt_uses_private_use_markers_and_katakana_reading() {
        let prompt =
            PromptFormat::ZenzV3.render(PromptInput::new("きょうはいいてんきです", "昨日は雨。"));
        assert_eq!(
            prompt,
            "\u{EE02}昨日は雨。\u{EE00}キョウハイイテンキデス\u{EE01}"
        );
    }

    #[test]
    fn kotoha_zenz_without_metadata_matches_the_zenz_v3_shape() {
        let prompt = PromptFormat::KotohaZenz.render(PromptInput::new("きょう", "天気"));
        assert_eq!(prompt, "\u{EE02}天気\u{EE00}キョウ\u{EE01}");
    }

    #[test]
    fn kotoha_zenz_renders_app_metadata_through_the_pua_channel() {
        let prompt = PromptFormat::KotohaZenz
            .render(PromptInput::new("きょう", "天気").with_metadata("editor", ""));
        assert_eq!(
            prompt,
            "\u{EE03}app=editor\u{EE02}天気\u{EE00}キョウ\u{EE01}"
        );
    }

    #[test]
    fn kotoha_zenz_renders_rag_metadata_through_the_pua_channel() {
        let prompt = PromptFormat::KotohaZenz
            .render(PromptInput::new("きょう", "天気").with_metadata("", "かなえ=佳苗"));
        assert_eq!(
            prompt,
            "\u{EE03}rag=かなえ=佳苗\u{EE02}天気\u{EE00}キョウ\u{EE01}"
        );
    }

    #[test]
    fn kotoha_zenz_renders_app_then_rag_in_one_metadata_channel() {
        let prompt = PromptFormat::KotohaZenz
            .render(PromptInput::new("きょう", "天気").with_metadata("editor", "かなえ=佳苗"));
        assert_eq!(
            prompt,
            "\u{EE03}app=editor;rag=かなえ=佳苗\u{EE02}天気\u{EE00}キョウ\u{EE01}"
        );
    }

    #[test]
    fn kotoha_zenz_omits_the_generic_app_domain() {
        let prompt = PromptFormat::KotohaZenz
            .render(PromptInput::new("きょう", "天気").with_metadata("generic", "かなえ=佳苗"));
        assert_eq!(
            prompt,
            "\u{EE03}rag=かなえ=佳苗\u{EE02}天気\u{EE00}キョウ\u{EE01}"
        );
        assert_eq!(
            PromptFormat::KotohaZenz
                .render(PromptInput::new("きょう", "天気").with_metadata("generic", "")),
            "\u{EE02}天気\u{EE00}キョウ\u{EE01}"
        );
    }

    #[test]
    fn zenz_reading_conversion_preserves_ascii_and_punctuation() {
        assert_eq!(
            reading_to_katakana("えーすいー2.0、です"),
            "エースイー2.0、デス"
        );
    }

    #[test]
    fn kotoha_v1_prompt_contains_metadata_context_reading_and_output_marker() {
        let prompt = PromptFormat::KotohaV1
            .render(PromptInput::new("きょう", "天気").with_metadata("editor", "買い物"));
        assert_eq!(prompt, "<app:editor><rag:買い物><ctx>天気<in>キョウ<out>");
    }

    #[test]
    fn kotoha_v1_converts_hiragana_reading_to_katakana_but_keeps_ascii_katakana_and_punctuation() {
        let render =
            |reading: &str| PromptFormat::KotohaV1.render(PromptInput::new(reading, "天気"));
        assert_eq!(render("きょう"), "<app:generic><ctx>天気<in>キョウ<out>");
        assert_eq!(render("キョウ"), "<app:generic><ctx>天気<in>キョウ<out>");
        assert_eq!(render("A-b.2、"), "<app:generic><ctx>天気<in>A-b.2、<out>");
    }

    #[test]
    fn kotoha_v1_empty_rag_omits_the_tag_and_empty_domain_defaults_to_generic() {
        let input = PromptInput::new("きょう", "天気");
        assert_eq!(
            PromptFormat::KotohaV1.render(input),
            "<app:generic><ctx>天気<in>キョウ<out>"
        );
        assert_eq!(
            PromptFormat::KotohaV1.render(input.with_metadata("editor", "")),
            "<app:editor><ctx>天気<in>キョウ<out>"
        );
        assert_eq!(
            PromptFormat::KotohaV1.render(input.with_metadata("", "買い物")),
            "<app:generic><rag:買い物><ctx>天気<in>キョウ<out>"
        );
    }

    #[test]
    fn zenz_stop_strings_are_the_specified_controls_newline_and_eos_text() {
        assert_eq!(
            PromptFormat::ZenzV3.stop_strings(),
            ["\u{EE00}", "\u{EE01}", "\u{EE02}", "\n", "</s>", "<s>"]
        );
    }

    #[test]
    fn kotoha_zenz_stop_strings_include_the_metadata_marker() {
        assert_eq!(
            PromptFormat::KotohaZenz.stop_strings(),
            [
                "\u{EE00}", "\u{EE01}", "\u{EE02}", "\u{EE03}", "\n", "</s>", "<s>"
            ]
        );
    }

    #[test]
    fn zenz_formats_truncate_at_a_bos_token_emitted_mid_completion() {
        for format in [PromptFormat::ZenzV3, PromptFormat::KotohaZenz] {
            let mut output = "春の雨<s>次".to_owned();
            assert!(format.truncate_at_stop(&mut output));
            assert_eq!(output, "春の雨");
        }
    }

    #[test]
    fn kotoha_stop_strings_cover_special_tokens_newline_and_prompt_markers() {
        let format = PromptFormat::KotohaV1;
        assert_eq!(
            format.stop_strings(),
            [
                "<|end_of_text|>",
                "<|im_end|>",
                "\n",
                "<app:",
                "<rag:",
                "<ctx>",
                "<in>",
                "<out>",
                "</app>",
                "</rag>",
                "</ctx>",
                "</in>",
                "</out>",
                "<br>",
                "<br/>",
                "<br />",
            ]
        );
        for stop in format.stop_strings() {
            let mut output = format!("<春>です{stop}次\n");
            assert!(format.truncate_at_stop(&mut output));
            assert_eq!(output, "<春>です");
        }
        let mut partial = "<春>です<ct".to_owned();
        assert!(!format.truncate_at_stop(&mut partial));
    }

    #[test]
    fn only_kotoha_prompts_add_bos() {
        assert!(PromptFormat::KotohaV1.adds_bos());
        assert!(!PromptFormat::ZenzV3.adds_bos());
        assert!(!PromptFormat::KotohaZenz.adds_bos());
    }

    #[test]
    fn detects_format_from_the_case_insensitive_filename() {
        for file in [
            "models/kotoha-ultra-310m-v1-Q8_0.gguf",
            "models/Kotoha_Ultra-310M.gguf",
            "models/zenz-kotoha-310m.gguf",
        ] {
            assert_eq!(
                PromptFormat::detect_from_path(Path::new(file)),
                PromptFormat::KotohaZenz
            );
        }
        for file in ["models/KOTOHA-350M.gguf", "models/LfM2-350M.gguf"] {
            assert_eq!(
                PromptFormat::detect_from_path(Path::new(file)),
                PromptFormat::KotohaV1
            );
        }
        for file in ["kotoha/zenz-v3.gguf", "lfm2/model.gguf", ""] {
            assert_eq!(
                PromptFormat::detect_from_path(Path::new(file)),
                PromptFormat::ZenzV3
            );
        }
    }
}
