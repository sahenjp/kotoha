//! Active application and window domain detection.
//!
//! The domain comes from the Fcitx5 input context (`ic->program()`) and, when
//! available, the compositor window title. Classification is deliberately
//! cheap and heuristic: it only steers which dynamic lexicon entries get
//! injected, so a wrong answer never breaks conversion.

use std::time::Duration;

use kotoha_core::DynamicEntry;
use serde::{Deserialize, Serialize};

use crate::proc::run_capture;

/// Coarse application classes that select a domain-specific lexicon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppDomain {
    /// Editors and IDEs.
    Code,
    /// Terminal emulators and shells.
    Terminal,
    /// Chat and messaging clients.
    Chat,
    /// Web browsers.
    Browser,
    /// Mail clients.
    Mail,
    /// Document editors and note taking tools.
    Doc,
    /// Anything unrecognized.
    #[default]
    General,
}

impl AppDomain {
    /// Stable lowercase tag used in the database and in `<ctx_rag>` hints.
    pub fn as_tag(&self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Terminal => "terminal",
            Self::Chat => "chat",
            Self::Browser => "browser",
            Self::Mail => "mail",
            Self::Doc => "doc",
            Self::General => "general",
        }
    }

    /// Inverse of [`AppDomain::as_tag`]; unknown tags map to `General`.
    pub fn from_tag(tag: &str) -> Self {
        match tag {
            "code" => Self::Code,
            "terminal" => Self::Terminal,
            "chat" => Self::Chat,
            "browser" => Self::Browser,
            "mail" => Self::Mail,
            "doc" => Self::Doc,
            _ => Self::General,
        }
    }
}

/// Maps a program name (and optional window title) onto an [`AppDomain`].
pub struct AppDomainDetector;

const CODE_PROGRAMS: &[&str] = &[
    "code",
    "codeblocks",
    "vscode",
    "codium",
    "zed",
    "neovim",
    "nvim",
    "vim",
    "gvim",
    "hx",
    "helix",
    "rustrover",
    "clion",
    "intellij",
    "cursor",
    "windsurf",
    "emacs",
    "sublime_text",
];

const TERMINAL_PROGRAMS: &[&str] = &[
    "kitty",
    "alacritty",
    "wezterm",
    "foot",
    "ghostty",
    "konsole",
    "tmux",
    "bash",
    "zsh",
    "fish",
    "xterm",
    "terminator",
    "gnome-terminal",
    "ptyxis",
];

const CHAT_PROGRAMS: &[&str] = &[
    "discord",
    "slack",
    "vesktop",
    "telegram",
    "element",
    "line",
    "signal",
    "mattermost",
    "zulip",
];

const BROWSER_PROGRAMS: &[&str] = &[
    "firefox",
    "chromium",
    "chrome",
    "brave",
    "helium",
    "zen",
    "vivaldi",
    "librewolf",
    "qutebrowser",
];

const MAIL_PROGRAMS: &[&str] = &["thunderbird", "geary", "mutt", "neomutt", "evolution"];

const DOC_PROGRAMS: &[&str] = &[
    "libreoffice",
    "obsidian",
    "notion",
    "typora",
    "logseq",
    "zathura",
    "evince",
];

const MAIL_TITLE_HINTS: &[&str] = &[
    "gmail",
    "inbox",
    "受信トレイ",
    "メール",
    "mail",
    "outlook",
    "protonmail",
];

impl AppDomainDetector {
    /// Classifies the focused application.
    ///
    /// The program name wins over the window title: a browser showing Gmail is
    /// still a browser for vocabulary purposes unless no program matches.
    pub fn classify(program: &str, window_title: Option<&str>) -> AppDomain {
        let base = normalize_program(program);
        if let Some(domain) = program_domain(&base) {
            return domain;
        }
        if let Some(title) = window_title
            && let Some(domain) = title_domain(title)
        {
            return domain;
        }
        AppDomain::General
    }
}

fn normalize_program(program: &str) -> String {
    let base = program.rsplit('/').next().unwrap_or(program);
    let base = base.rsplit(':').next().unwrap_or(base);
    let base = base.to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_owned()
}

fn program_matches(base: &str, name: &str) -> bool {
    if base == name {
        return true;
    }
    // Flatpak and desktop identifiers put the application in the last segment
    // (`org.mozilla.firefox`, `org.telegram.desktop`).
    if base
        .split(['.', '-', '_', ' ', '/'])
        .any(|segment| segment == name)
    {
        return true;
    }
    // Match multi-word names like `gnome-terminal-server` only at a word boundary.
    base.strip_prefix(name).is_some_and(|rest| {
        rest.chars()
            .next()
            .is_none_or(|ch| !ch.is_ascii_alphanumeric())
    })
}

fn program_domain(base: &str) -> Option<AppDomain> {
    let groups = [
        (CODE_PROGRAMS, AppDomain::Code),
        (TERMINAL_PROGRAMS, AppDomain::Terminal),
        (CHAT_PROGRAMS, AppDomain::Chat),
        (BROWSER_PROGRAMS, AppDomain::Browser),
        (MAIL_PROGRAMS, AppDomain::Mail),
        (DOC_PROGRAMS, AppDomain::Doc),
    ];
    groups
        .into_iter()
        .find(|(names, _)| names.iter().any(|name| program_matches(base, name)))
        .map(|(_, domain)| domain)
}

fn title_domain(title: &str) -> Option<AppDomain> {
    let lowered = title.to_ascii_lowercase();
    MAIL_TITLE_HINTS
        .iter()
        .any(|hint| lowered.contains(hint))
        .then_some(AppDomain::Mail)
}

/// Reads the focused window from a Hyprland compositor.
///
/// Returns `(program, title)`. Returns `None` when the session is not Hyprland,
/// when `hyprctl` is unavailable, or when it exceeds a 250 ms budget; it never
/// panics and never blocks the caller for long.
pub fn detect_hyprland_active_window() -> Option<(String, String)> {
    let signature = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
    if signature.is_empty() {
        return None;
    }
    let output = run_capture(
        "hyprctl",
        &["activewindow", "-j"],
        Duration::from_millis(250),
    )?;
    let value: serde_json::Value = serde_json::from_str(&output).ok()?;
    let text = |key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
    };
    let class = text("class");
    let initial_class = text("initialClass");
    let program = if class.is_empty() {
        initial_class
    } else {
        class
    };
    let title = text("title");
    if program.is_empty() && title.is_empty() {
        return None;
    }
    Some((program.to_owned(), title.to_owned()))
}

const CODE_TERMS: &[(&str, &str, i16)] = &[
    ("ぷるりく", "プルリク", -9_000),
    ("まーじ", "マージ", -9_000),
    ("ばぐ", "バグ", -9_000),
    ("こみっと", "コミット", -9_000),
    ("でぷろい", "デプロイ", -9_000),
    ("かたあんぜん", "型安全", -9_000),
    ("らすと", "Rust", -9_000),
    ("ぎっと", "Git", -9_000),
    ("どっかー", "Docker", -9_000),
    ("えーぴーあい", "API", -9_000),
    ("れぽ", "レポ", -9_000),
    ("ぶらんち", "ブランチ", -9_000),
];

const MAIL_TERMS: &[(&str, &str, i16)] = &[
    ("おつかれ", "お疲れ様です", -7_000),
    ("よろしく", "よろしくお願いいたします", -7_000),
];

const CHAT_TERMS: &[(&str, &str, i16)] =
    &[("おつかれ", "おつかれ", -7_000), ("よろ", "よろ", -7_000)];

/// Dynamic lexicon entries curated for `domain`.
///
/// The entries carry a negative word cost so the surface wins over the
/// unknown-token fallback without needing a dictionary rebuild.
pub fn domain_dynamic_entries(domain: AppDomain) -> Vec<DynamicEntry> {
    let terms = match domain {
        AppDomain::Code | AppDomain::Terminal => CODE_TERMS,
        AppDomain::Mail => MAIL_TERMS,
        AppDomain::Chat => CHAT_TERMS,
        AppDomain::Browser | AppDomain::Doc | AppDomain::General => &[],
    };
    terms
        .iter()
        .map(|&(reading, surface, cost)| DynamicEntry {
            reading: reading.to_owned(),
            surface: surface.to_owned(),
            lid: 0,
            rid: 0,
            cost,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_known_programs() {
        for (program, domain) in [
            ("code", AppDomain::Code),
            ("zed", AppDomain::Code),
            ("nvim", AppDomain::Code),
            ("neovim", AppDomain::Code),
            ("vim", AppDomain::Code),
            ("hx", AppDomain::Code),
            ("rustrover", AppDomain::Code),
            ("clion", AppDomain::Code),
            ("cursor", AppDomain::Code),
            ("windsurf", AppDomain::Code),
            ("kitty", AppDomain::Terminal),
            ("alacritty", AppDomain::Terminal),
            ("wezterm", AppDomain::Terminal),
            ("foot", AppDomain::Terminal),
            ("ghostty", AppDomain::Terminal),
            ("konsole", AppDomain::Terminal),
            ("tmux", AppDomain::Terminal),
            ("bash", AppDomain::Terminal),
            ("zsh", AppDomain::Terminal),
            ("fish", AppDomain::Terminal),
            ("discord", AppDomain::Chat),
            ("slack", AppDomain::Chat),
            ("vesktop", AppDomain::Chat),
            ("telegram", AppDomain::Chat),
            ("element", AppDomain::Chat),
            ("line", AppDomain::Chat),
            ("signal", AppDomain::Chat),
            ("firefox", AppDomain::Browser),
            ("chromium", AppDomain::Browser),
            ("chrome", AppDomain::Browser),
            ("brave", AppDomain::Browser),
            ("helium", AppDomain::Browser),
            ("zen", AppDomain::Browser),
            ("vivaldi", AppDomain::Browser),
            ("thunderbird", AppDomain::Mail),
            ("geary", AppDomain::Mail),
            ("mutt", AppDomain::Mail),
            ("libreoffice", AppDomain::Doc),
            ("obsidian", AppDomain::Doc),
            ("notion", AppDomain::Doc),
            ("typora", AppDomain::Doc),
        ] {
            assert_eq!(
                AppDomainDetector::classify(program, None),
                domain,
                "program {program}"
            );
        }
    }

    #[test]
    fn handles_desktop_identifiers_and_paths() {
        assert_eq!(
            AppDomainDetector::classify("org.mozilla.firefox", None),
            AppDomain::Browser
        );
        assert_eq!(
            AppDomainDetector::classify("org.telegram.desktop", None),
            AppDomain::Chat
        );
        assert_eq!(
            AppDomainDetector::classify("/usr/bin/kitty", None),
            AppDomain::Terminal
        );
        assert_eq!(
            AppDomainDetector::classify("libreoffice-writer", None),
            AppDomain::Doc
        );
        assert_eq!(
            AppDomainDetector::classify("Code.exe", None),
            AppDomain::Code
        );
    }

    #[test]
    fn does_not_match_short_aliases_inside_words() {
        assert_eq!(
            AppDomainDetector::classify("hxro", None),
            AppDomain::General
        );
        assert_eq!(
            AppDomainDetector::classify("linear", None),
            AppDomain::General
        );
        assert_eq!(
            AppDomainDetector::classify("zenity", None),
            AppDomain::General
        );
        assert_eq!(
            AppDomainDetector::classify("zen-browser", None),
            AppDomain::Browser
        );
        assert_eq!(
            AppDomainDetector::classify("gnome-terminal-server", None),
            AppDomain::Terminal
        );
        assert_eq!(
            AppDomainDetector::classify("codeblocks", None),
            AppDomain::Code
        );
        assert_eq!(
            AppDomainDetector::classify("passport", None),
            AppDomain::General
        );
    }

    #[test]
    fn falls_back_to_window_title_for_mail() {
        assert_eq!(
            AppDomainDetector::classify("unknown-app", Some("Inbox - Gmail")),
            AppDomain::Mail
        );
        assert_eq!(
            AppDomainDetector::classify("unknown-app", Some("受信トレイ")),
            AppDomain::Mail
        );
        assert_eq!(
            AppDomainDetector::classify("unknown-app", Some("notes.txt")),
            AppDomain::General
        );
    }

    #[test]
    fn program_wins_over_title() {
        assert_eq!(
            AppDomainDetector::classify("firefox", Some("Inbox - Gmail")),
            AppDomain::Browser
        );
    }

    #[test]
    fn tags_round_trip() {
        for domain in [
            AppDomain::Code,
            AppDomain::Terminal,
            AppDomain::Chat,
            AppDomain::Browser,
            AppDomain::Mail,
            AppDomain::Doc,
            AppDomain::General,
        ] {
            assert_eq!(AppDomain::from_tag(domain.as_tag()), domain);
        }
        assert_eq!(AppDomain::from_tag("nope"), AppDomain::General);
        assert_eq!(AppDomain::default(), AppDomain::General);
    }

    #[test]
    fn domain_entries_are_curated_and_costed() {
        let code = domain_dynamic_entries(AppDomain::Code);
        assert!(code.iter().any(|entry| entry.reading == "ぷるりく"
            && entry.surface == "プルリク"
            && entry.cost < 0));
        assert!(code.iter().any(|entry| entry.surface == "型安全"));
        assert!(code.iter().any(|entry| entry.surface == "API"));
        assert_eq!(code, domain_dynamic_entries(AppDomain::Terminal));
        assert!(
            domain_dynamic_entries(AppDomain::Mail)
                .iter()
                .any(|entry| entry.surface == "お疲れ様です")
        );
        assert!(
            domain_dynamic_entries(AppDomain::Mail)
                .iter()
                .any(|entry| entry.surface == "よろしくお願いいたします")
        );
        assert!(
            domain_dynamic_entries(AppDomain::Chat)
                .iter()
                .any(|entry| entry.reading == "よろ" && entry.surface == "よろ")
        );
        assert!(domain_dynamic_entries(AppDomain::General).is_empty());
        assert!(domain_dynamic_entries(AppDomain::Browser).is_empty());
        assert!(domain_dynamic_entries(AppDomain::Doc).is_empty());
    }

    #[test]
    fn hyprland_detection_never_panics() {
        // Without a compositor the probe degrades to `None`; on a live
        // Hyprland session it may return a window. Either way: no panic.
        let detected = detect_hyprland_active_window();
        if std::env::var("HYPRLAND_INSTANCE_SIGNATURE").is_err() {
            assert!(detected.is_none());
        }
    }
}
