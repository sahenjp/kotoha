use kotoha_core::hira_to_kata;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptFormat {
    #[default]
    ZenzV3,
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
    pub fn render(&self, input: PromptInput<'_>) -> String {
        match self {
            Self::ZenzV3 => {
                let reading = reading_to_katakana(input.reading);
                format!("\u{EE02}{}\u{EE00}{reading}\u{EE01}", input.context)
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
                prompt.push_str(input.reading);
                prompt.push_str("<out>");
                prompt
            }
        }
    }

    pub fn stop_strings(&self) -> &'static [&'static str] {
        match self {
            Self::ZenzV3 => &["\u{EE00}", "\u{EE01}", "\u{EE02}", "\n", "</s>"],
            Self::KotohaV1 => &["\n", "</s>"],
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
        assert_eq!(prompt, "<app:editor><rag:買い物><ctx>天気<in>きょう<out>");
    }

    #[test]
    fn kotoha_v1_empty_rag_omits_the_tag_and_empty_domain_defaults_to_generic() {
        let input = PromptInput::new("きょう", "天気");
        assert_eq!(
            PromptFormat::KotohaV1.render(input),
            "<app:generic><ctx>天気<in>きょう<out>"
        );
        assert_eq!(
            PromptFormat::KotohaV1.render(input.with_metadata("editor", "")),
            "<app:editor><ctx>天気<in>きょう<out>"
        );
        assert_eq!(
            PromptFormat::KotohaV1.render(input.with_metadata("", "買い物")),
            "<app:generic><rag:買い物><ctx>天気<in>きょう<out>"
        );
    }

    #[test]
    fn zenz_stop_strings_are_the_specified_controls_newline_and_eos_text() {
        assert_eq!(
            PromptFormat::ZenzV3.stop_strings(),
            ["\u{EE00}", "\u{EE01}", "\u{EE02}", "\n", "</s>"]
        );
    }
}
