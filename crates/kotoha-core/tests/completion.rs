use kotoha_core::{ConvertOptions, LiveSession, MemoryLexicon, SessionMode, SessionOptions};

#[test]
fn tab_completion_is_exposed_accepted_and_committed_cleanly() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("よろし", &lexicon);
    live.set_tab_completion(Some("よろしくお願いします".to_owned()));
    let view = live.view();
    assert_eq!(view.tab_completion.as_deref(), Some("よろしくお願いします"));
    assert_eq!(
        serde_json::to_value(&view).unwrap()["tab_completion"],
        "よろしくお願いします"
    );

    assert!(live.accept_tab_completion(
        &lexicon,
        ConvertOptions::default(),
        Some("よろしくおねがいします"),
        "よろしくお願いします",
    ));
    let view = live.view();
    assert_eq!(view.mode, SessionMode::LiveComposing);
    assert_eq!(view.reading, "よろしくおねがいします");
    assert_eq!(view.display_text, "よろしくお願いします");
    assert_eq!(view.tab_completion, None);

    let commit = live.commit();
    assert_eq!(commit.text, "よろしくお願いします");
    assert_eq!(commit.reading, "よろしくおねがいします");
}

#[test]
fn invalid_tab_completion_is_rejected_without_editing() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("あ", &lexicon);
    let before = live.view();
    assert!(!live.accept_tab_completion(&lexicon, ConvertOptions::default(), None, "",));
    assert_eq!(live.view().reading, before.reading);
    assert_eq!(live.view().display_text, before.display_text);
}

#[test]
fn tab_completion_rejects_repeating_the_current_suffix() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("きがきくねぇたべました", &lexicon);
    let before = live.view();
    for surface in [
        before.display_text.as_str(),
        "たべました",
        "きがきくねぇたべましたたべました",
    ] {
        assert!(!live.accept_tab_completion(&lexicon, ConvertOptions::default(), None, surface));
    }
    let after = live.view();
    assert_eq!(after.revision, before.revision);
    assert_eq!(after.reading, before.reading);
    assert_eq!(after.display_text, before.display_text);
}

#[test]
fn typo_correction_is_selectable_when_original_path_is_unknown() {
    let mut typo_lexicon = MemoryLexicon::new();
    typo_lexicon.insert("やっぱり", "やっぱり", 1, 1, 0);

    let mut typo_session = LiveSession::new();
    let view = typo_session.push_kana("いつぱい", &typo_lexicon);
    assert!(
        !view.display_text.starts_with("いっぱい"),
        "without a dictionary correction the unknown path must remain"
    );

    let mut typo_session = LiveSession::new();
    typo_session.push_kana("やぱり", &typo_lexicon);
    let view = typo_session.convert(&typo_lexicon);
    assert_eq!(view.candidates[0], "やぱり");
    assert!(
        view.candidates
            .iter()
            .any(|candidate| candidate == "やっぱり")
    );
    assert_eq!(view.display_text, "やぱり");

    let mut clean_lexicon = MemoryLexicon::new();
    clean_lexicon.insert("やっぱり", "やっぱり", 1, 1, 0);
    clean_lexicon.insert("やぱり", "ヤパリ", 1, 1, 100);
    let mut clean_session = LiveSession::new();
    let view = clean_session.push_kana("やっぱり", &clean_lexicon);
    assert_eq!(view.candidates[0], "やっぱり");
    assert_eq!(view.display_text, "やっぱり");
    assert!(
        view.candidates
            .iter()
            .any(|candidate| candidate == "ヤパリ")
    );
}

#[test]
fn typo_correction_can_be_disabled_and_new_options_default_enabled() {
    let default_options = SessionOptions::default();
    assert!(default_options.enable_typo_correction);
    assert!(default_options.enable_embedding_prediction);

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("やっぱり", "やっぱり", 1, 1, 0);
    let mut live = LiveSession::with_options(SessionOptions {
        enable_typo_correction: false,
        ..SessionOptions::default()
    });
    let view = live.push_kana("やぱり", &lexicon);
    assert!(
        !view
            .candidates
            .iter()
            .any(|candidate| candidate == "やっぱり")
    );
}
