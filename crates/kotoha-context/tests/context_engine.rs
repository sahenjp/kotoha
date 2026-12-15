//! End-to-end tests for the multi-tier context engine, including conversion
//! through `kotoha_core::convert_nbest`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kotoha_context::{
    AppDomain, AppDomainDetector, ClipboardContext, ClipboardProvider, ContextManager, HistoryDb,
    PrivacyGuard,
};
use kotoha_core::{ConvertOptions, Lattice, MemoryLexicon};

struct FixedProvider(&'static str);

impl ClipboardProvider for FixedProvider {
    fn read_text(&self) -> Option<String> {
        Some(self.0.to_owned())
    }
}

fn temp_path(label: &str) -> PathBuf {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    std::env::temp_dir().join(format!(
        "kotoha-context-it-{label}-{}-{unique}.sqlite",
        std::process::id()
    ))
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(path.with_extension("sqlite-wal"));
    let _ = std::fs::remove_file(path.with_extension("sqlite-shm"));
}

fn manager_at_code() -> ContextManager {
    let mut manager = ContextManager::in_memory().expect("memory manager");
    manager.set_focus("code", Some("~/Projects/IME"), Some(""), false);
    manager
}

#[test]
fn recorded_date_reaches_the_lattice() {
    let mut manager = manager_at_code();
    manager
        .record_commit("イチガツツイタチ", "1月1日", true)
        .expect("record");
    let snapshot = manager
        .build_snapshot("イチガツツイタチ")
        .expect("snapshot");
    let injected = snapshot
        .dynamic_entries
        .iter()
        .find(|entry| entry.surface == "1月1日")
        .expect("1月1日 must be injected");
    assert!(injected.cost < 0, "dynamic entry must be a shortcut");

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("いちがつ", "一月", 1, 1, 5_000);
    lexicon.insert("ついたち", "一日", 1, 1, 5_000);

    let baseline =
        Lattice::new().convert_nbest(&lexicon, "いちがつついたち", 3, ConvertOptions::default());
    assert_eq!(baseline[0].surface, "一月一日");

    let boosted = Lattice::new().convert_nbest(
        &lexicon,
        "いちがつついたち",
        3,
        ConvertOptions {
            dynamic_entries: snapshot.dynamic_entries.clone(),
            ..ConvertOptions::default()
        },
    );
    assert_eq!(boosted[0].surface, "1月1日");
}

#[test]
fn correction_boost_reranks_an_existing_dictionary_entry() {
    let mut manager = manager_at_code();
    manager.set_focus("discord", Some("#general"), Some(""), false);
    manager
        .record_commit("カナエ", "佳苗", true)
        .expect("record");
    manager
        .record_commit("カナエ", "佳苗", true)
        .expect("record");
    let snapshot = manager.build_snapshot("カナエ").expect("snapshot");
    assert!(
        snapshot
            .history_boosts
            .contains_key(&("かなえ".to_owned(), "佳苗".to_owned()))
    );

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("かなえ", "加苗", 1, 1, 2_000);
    lexicon.insert("かなえ", "佳苗", 1, 1, 4_000);

    let baseline = Lattice::new().convert_nbest(&lexicon, "かなえ", 2, ConvertOptions::default());
    assert_eq!(baseline[0].surface, "加苗");

    let boosted = Lattice::new().convert_nbest(
        &lexicon,
        "かなえ",
        2,
        ConvertOptions {
            history_boosts: Some(&snapshot.history_boosts),
            ..ConvertOptions::default()
        },
    );
    assert_eq!(boosted[0].surface, "佳苗");
}

#[test]
fn domain_entries_convert_without_a_dictionary() {
    let mut manager = manager_at_code();
    let snapshot = manager.build_snapshot("ぷるりく").expect("snapshot");
    assert_eq!(snapshot.app_domain, AppDomain::Code);
    assert!(
        snapshot
            .dynamic_entries
            .iter()
            .any(|entry| entry.surface == "プルリク")
    );

    let lexicon = MemoryLexicon::new();
    let paths = Lattice::new().convert_nbest(
        &lexicon,
        "ぷるりく",
        2,
        ConvertOptions {
            dynamic_entries: snapshot.dynamic_entries.clone(),
            ..ConvertOptions::default()
        },
    );
    assert_eq!(paths[0].surface, "プルリク");

    // The same reading in a chat window must not get the engineering terms.
    manager.set_focus("discord", Some("#random"), Some(""), false);
    let chat = manager.build_snapshot("ぷるりく").expect("snapshot");
    assert_eq!(chat.app_domain, AppDomain::Chat);
    assert!(
        chat.dynamic_entries
            .iter()
            .all(|entry| entry.surface != "プルリク")
    );
}

#[test]
fn mail_domain_prefers_polite_greetings() {
    let mut manager = ContextManager::in_memory().expect("memory manager");
    manager.set_focus("thunderbird", Some("Inbox"), Some(""), false);
    let snapshot = manager.build_snapshot("おつかれ").expect("snapshot");
    assert_eq!(snapshot.app_domain, AppDomain::Mail);
    let lexicon = MemoryLexicon::new();
    let paths = Lattice::new().convert_nbest(
        &lexicon,
        "おつかれ",
        2,
        ConvertOptions {
            dynamic_entries: snapshot.dynamic_entries.clone(),
            ..ConvertOptions::default()
        },
    );
    assert_eq!(paths[0].surface, "お疲れ様です");

    manager.set_focus("slack", Some("#general"), Some(""), false);
    let chat = manager.build_snapshot("おつかれ").expect("snapshot");
    let chat_paths = Lattice::new().convert_nbest(
        &lexicon,
        "おつかれ",
        2,
        ConvertOptions {
            dynamic_entries: chat.dynamic_entries.clone(),
            ..ConvertOptions::default()
        },
    );
    assert_eq!(chat_paths[0].surface, "おつかれ");
}

#[test]
fn sensitive_focus_emits_nothing_and_remembers_nothing() {
    let mut manager = ContextManager::in_memory().expect("memory manager");
    manager
        .record_commit("カナエ", "佳苗", true)
        .expect("record before focus");
    assert_eq!(manager.history().entry_count().expect("count"), 1);
    let context_before_focus = manager.left_context().to_owned();

    manager.set_focus("1password", Some("Vault"), Some("hunter2"), true);
    assert!(manager.is_sensitive());

    let snapshot = manager.build_snapshot("カナエ").expect("snapshot");
    assert!(snapshot.is_sensitive);
    assert!(snapshot.dynamic_entries.is_empty());
    assert!(snapshot.history_boosts.is_empty());
    assert!(snapshot.rag_hints.is_empty());
    assert!(snapshot.clipboard_terms.is_empty());
    assert_eq!(snapshot.left_context, "");
    assert_eq!(snapshot.format_rag_prefix(), "");

    // No write, no buffer growth, no clipboard read while sensitive. The
    // rolling buffer keeps the pre-focus text but is never extended or emitted.
    manager.record_commit("カナエ", "佳苗", true).expect("noop");
    assert_eq!(manager.history().entry_count().expect("count"), 1);
    assert_eq!(manager.left_context(), context_before_focus);
    let provider = FixedProvider("SecretTerm");
    assert!(!manager.ingest_clipboard(&provider, "1password"));

    // Clearing the focus restores normal behaviour.
    manager.set_focus("kitty", Some("zsh"), Some(""), false);
    assert!(!manager.is_sensitive());
    assert!(!manager.build_snapshot("カナエ").expect("sm").is_sensitive);
}

#[test]
fn password_field_blocks_even_a_harmless_program() {
    assert!(PrivacyGuard::is_sensitive("kitty", true, ""));
    let mut manager = manager_at_code();
    manager.set_focus("kitty", Some("zsh"), Some(""), true);
    assert!(manager.is_sensitive());
    assert!(
        manager
            .build_snapshot("かなえ")
            .expect("snapshot")
            .dynamic_entries
            .is_empty()
    );
}

#[test]
fn clipboard_terms_require_opt_in() {
    let mut manager = manager_at_code();
    let provider = FixedProvider("設計メモ ContextManager の話");
    assert!(!manager.ingest_clipboard(&provider, "obsidian"));
    assert!(
        manager
            .build_snapshot("せっけい")
            .expect("snapshot")
            .clipboard_terms
            .is_empty()
    );

    manager.set_clipboard_enabled(true);
    assert!(manager.ingest_clipboard(&provider, "obsidian"));
    let snapshot = manager.build_snapshot("せっけい").expect("snapshot");
    assert!(
        snapshot
            .clipboard_terms
            .contains(&"ContextManager".to_owned())
    );
    assert!(snapshot.format_rag_prefix().contains("<ctx_clip>"));

    manager.set_clipboard_enabled(false);
    assert!(
        manager
            .build_snapshot("せっけい")
            .expect("snapshot")
            .clipboard_terms
            .is_empty()
    );
}

#[test]
fn rolling_context_is_bounded_and_feeds_affinity() {
    let mut manager = manager_at_code();
    manager.set_max_context_chars(5);
    manager
        .record_commit("カナエ", "佳苗", true)
        .expect("record");
    manager
        .record_commit("タロウ", "太郎", false)
        .expect("record");
    manager
        .record_commit("ハナコ", "花子", false)
        .expect("record");
    let context = manager.left_context().to_owned();
    assert_eq!(context.chars().count(), 5);
    assert!(context.ends_with("花子"), "got {context}");
    assert_eq!(context, "苗太郎花子");

    manager.set_max_context_chars(512);
    manager.clear_context();
    assert_eq!(manager.left_context(), "");

    // Surrounding text takes part in affinity scoring.
    manager.set_focus("discord", Some("#general"), Some("れんらく"), false);
    manager
        .record_commit("かなえ", "佳苗", true)
        .expect("record");
    let snapshot = manager.build_snapshot("ゆめをかなえ").expect("snapshot");
    assert!(
        snapshot.rag_hints.iter().any(|hint| hint.surface == "佳苗"),
        "remembered context should rescue the guarded match"
    );
}

#[test]
fn history_survives_a_reopen_on_disk() {
    let path = temp_path("reopen");
    cleanup(&path);
    {
        let mut manager = ContextManager::open(&path).expect("open");
        manager.set_focus("thunderbird", Some("Inbox"), None, false);
        manager
            .record_commit("イチガツツイタチ", "1月1日", true)
            .expect("record");
        manager
            .record_commit("アライ", "荒井", false)
            .expect("record");
    }
    {
        let mut manager = ContextManager::open(&path).expect("reopen");
        manager.set_focus("thunderbird", Some("Inbox"), None, false);
        let snapshot = manager
            .build_snapshot("いちがつついたちに")
            .expect("snapshot");
        assert!(
            snapshot
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface == "1月1日")
        );
        assert_eq!(manager.history().entry_count().expect("count"), 2);

        // The interference guard also survives the round trip.
        let guarded = manager.build_snapshot("ふくをあらい").expect("snapshot");
        assert!(
            guarded
                .dynamic_entries
                .iter()
                .all(|entry| entry.surface != "荒井")
        );
    }
    cleanup(&path);
}

#[test]
fn clipboard_never_leaks_a_secret_through_the_manager() {
    let mut manager = manager_at_code();
    manager.set_clipboard_enabled(true);
    for secret in [
        "sk-proj-abcdefghijklmnopqrstuvwxyz",
        "AKIAIOSFODNN7EXAMPLE",
        "-----BEGIN RSA PRIVATE KEY-----",
        "4111 1111 1111 1111",
        "dGhpcy1pcy1hLXNlY3JldC1wYXNzd29yZA==",
    ] {
        assert!(
            !manager.ingest_clipboard(&FixedProvider(secret), "firefox"),
            "{secret} must be rejected"
        );
    }
    assert!(
        manager
            .build_snapshot("ひみつ")
            .expect("snapshot")
            .clipboard_terms
            .is_empty()
    );
}

#[test]
fn clipboard_context_is_isolated_from_disk() {
    let mut context = ClipboardContext::new().with_ttl(Duration::from_secs(1));
    context.set_enabled(true);
    let now = Instant::now();
    assert!(context.ingest("Kotoha の設計メモ", "kitty", now));
    assert!(!context.extract_terms(now).is_empty());
    // TTL is the only lifetime; no file, no path, no serialization.
    assert!(
        context
            .extract_terms(now + Duration::from_secs(2))
            .is_empty()
    );
}

#[test]
fn domain_classification_is_consistent_with_the_snapshot() {
    let mut manager = ContextManager::in_memory().expect("memory manager");
    for (program, expected) in [
        ("code", AppDomain::Code),
        ("alacritty", AppDomain::Terminal),
        ("telegram", AppDomain::Chat),
        ("firefox", AppDomain::Browser),
        ("geary", AppDomain::Mail),
        ("obsidian", AppDomain::Doc),
        ("mpv", AppDomain::General),
    ] {
        manager.set_focus(program, None, None, false);
        assert_eq!(manager.app_domain(), expected, "{program}");
        assert_eq!(
            AppDomainDetector::classify(program, None),
            manager.build_snapshot("").expect("snapshot").app_domain
        );
    }
}

#[test]
fn history_db_reports_its_own_state() {
    let mut db = HistoryDb::open_in_memory().expect("db");
    assert_eq!(db.entry_count().expect("count"), 0);
    db.record_commit("カナエ", "佳苗", AppDomain::Chat, "", true)
        .expect("record");
    assert_eq!(db.entry_count().expect("count"), 1);
    assert_eq!(db.correction_count("カナエ", "佳苗").expect("count"), 1);
    assert_eq!(db.correction_events("カナエ", "佳苗").expect("events"), 1);
}

#[test]
fn utility_and_dictionary_entries_rank_in_the_lattice() {
    let mut manager = ContextManager::in_memory().unwrap();
    manager.set_special_dict_options(kotoha_context::SpecialDictOptions {
        slang_conversions: true,
        ..Default::default()
    });
    manager.set_datetime_candidates_enabled(true);
    manager
        .user_dict_mut()
        .import_mozc_tsv("あおい\t碧衣\t人名");
    manager.record_commit("あおい", "青い", true).unwrap();
    manager
        .record_commit("るいず", kotoha_context::LOUISE_COPYPASTA, true)
        .unwrap();
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("なう", "ナウ", 0, 0, 6000);
    lexicon.insert("きょう", "今日", 0, 0, 5000);
    lexicon.insert("るいず", "ルイズ", 0, 0, 5000);
    lexicon.insert("あおい", "青い", 0, 0, 5000);
    let mut convert = |reading: &str| {
        let snapshot = manager.build_snapshot(reading).unwrap();
        Lattice::new().convert_nbest(
            &lexicon,
            reading,
            4,
            ConvertOptions {
                dynamic_entries: snapshot.dynamic_entries,
                history_boosts: Some(&snapshot.history_boosts),
                ..ConvertOptions::default()
            },
        )
    };
    assert!(convert("なう")[0].surface.starts_with("なう("));
    let today = convert("きょう");
    assert_eq!(today[0].surface, "今日");
    assert!(today[1].surface.contains('/'));
    let louise = convert("るいず");
    assert_eq!(louise[0].surface, "ルイズ");
    assert_eq!(louise[1].surface, kotoha_context::LOUISE_COPYPASTA);
    assert_eq!(
        convert("るいずこぴぺ")[0].surface,
        kotoha_context::LOUISE_COPYPASTA
    );
    assert_eq!(convert("あおい")[0].surface, "碧衣");
    assert_eq!(convert("=12*34")[0].surface, "408");
}

#[test]
fn substring_history_does_not_poison_whole_word_conversion() {
    let mut manager = manager_at_code();
    manager.record_commit("ほう", "砲", false).unwrap();
    manager.record_commit("ほう", "砲", true).unwrap();
    manager.record_commit("ひほう", "日砲", false).unwrap();
    manager.record_commit("ひほう", "ひほう", true).unwrap();

    let snapshot = manager.build_snapshot("ひほう").unwrap();
    assert!(
        snapshot
            .dynamic_entries
            .iter()
            .any(|entry| entry.reading == "ひほう" && entry.surface == "日砲"),
        "the exact personal choice must survive"
    );
    assert!(
        snapshot
            .dynamic_entries
            .iter()
            .any(|entry| entry.reading == "ひほう" && entry.surface == "ひほう"),
        "the corrected exact literal must survive"
    );
    assert!(
        snapshot
            .dynamic_entries
            .iter()
            .all(|entry| !(entry.reading == "ほう" && entry.surface == "砲")),
        "a substring of one continuous word must not become a lattice shortcut"
    );

    let mut lexicon = MemoryLexicon::new();
    for (surface, cost) in [("秘宝", 4_000), ("秘法", 4_500), ("悲報", 5_000)] {
        lexicon.insert("ひほう", surface, 0, 0, cost);
    }
    for (surface, cost) in [
        ("火", 900),
        ("非", 1_000),
        ("被", 1_100),
        ("費", 1_200),
        ("陽", 1_300),
    ] {
        lexicon.insert("ひ", surface, 0, 0, cost);
    }

    let baseline = Lattice::new().convert_nbest(&lexicon, "ひほう", 8, ConvertOptions::default());
    assert_eq!(
        baseline
            .iter()
            .take(3)
            .map(|path| path.surface.as_str())
            .collect::<Vec<_>>(),
        ["秘宝", "秘法", "悲報"]
    );

    let boosted = Lattice::new().convert_nbest(
        &lexicon,
        "ひほう",
        8,
        ConvertOptions {
            dynamic_entries: snapshot.dynamic_entries,
            history_boosts: Some(&snapshot.history_boosts),
            ..ConvertOptions::default()
        },
    );
    let surfaces = boosted
        .iter()
        .map(|path| path.surface.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        surfaces[..5],
        ["ひほう", "日砲", "秘宝", "秘法", "悲報"],
        "exact personal choices should lead without evicting normal exact choices"
    );
    for normal in ["秘宝", "秘法", "悲報"] {
        assert!(
            surfaces.contains(&normal),
            "normal exact candidate {normal} missing from {surfaces:?}"
        );
    }
    for poisoned in ["火砲", "非砲", "ひ砲", "被砲", "費砲", "陽砲"] {
        assert!(
            !surfaces.contains(&poisoned),
            "substring history poisoned the whole-word candidates: {surfaces:?}"
        );
    }
}
