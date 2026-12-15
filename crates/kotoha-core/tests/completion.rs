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

fn type_ascii(session: &mut LiveSession, lexicon: &MemoryLexicon, input: &str) {
    for ch in input.chars() {
        session.push_ascii(ch, lexicon);
    }
}

fn typo_target_lexicon() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface) in [
        ("やっぱり", "やっぱり"),
        ("よろしく", "よろしく"),
        ("しゃしん", "写真"),
        ("こんにちは", "こんにちは"),
        ("ありがとう", "ありがとう"),
        ("おはよう", "おはよう"),
    ] {
        lexicon.insert(reading, surface, 1, 1, 100);
    }
    // High-cost partial words make the mistyped original a valid but much
    // worse multi-segment path, matching the shape of the real dictionary.
    for reading in [
        "や", "ぱり", "よろ", "くし", "しや", "しん", "こん", "いち", "は", "わ", "あり", "た",
        "おう", "おは", "ゆお",
    ] {
        lexicon.insert(reading, reading, 1, 1, 5_000);
    }
    lexicon.set_segment_boundary(1, 1, true);
    lexicon
}

#[test]
fn typo_corrections_are_reachable_in_live_and_selection_popups() {
    let lexicon = typo_target_lexicon();
    for (input, expected) in [
        ("yapari", "やっぱり"),
        ("yorokusi", "よろしく"),
        ("siyasinn", "写真"),
        ("konnitiha", "こんにちは"),
        ("konnichiha", "こんにちは"),
        ("konnitiwa", "こんにちは"),
        ("arigtaou", "ありがとう"),
        ("ohayuo", "おはよう"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        let live_view = live.view();
        let live_rank = live_view
            .candidates
            .iter()
            .position(|candidate| candidate == expected)
            .unwrap_or_else(|| {
                panic!("{input} live misses {expected}: {:?}", live_view.candidates)
            });
        assert!(live_rank < 9, "{input} live rank {live_rank}");

        let selected = live.convert(&lexicon);
        let selected_rank = selected
            .candidates
            .iter()
            .position(|candidate| candidate == expected)
            .unwrap_or_else(|| {
                panic!(
                    "{input} selection misses {expected}: {:?}",
                    selected.candidates
                )
            });
        assert!(selected_rank < 9, "{input} selection rank {selected_rank}");
        assert_eq!(selected.candidates[0], selected.display_text);
    }
}

#[test]
fn correction_keeps_whole_word_when_a_learned_fragment_is_cheaper() {
    let mut lexicon = typo_target_lexicon();
    lexicon.insert("しゃ", "者", 1, 1, -12_000);
    lexicon.insert("しん", "新", 1, 1, -12_000);
    lexicon.insert("こん", "今", 1, 1, -12_000);
    for (keys, expected) in [("siyasinn", "写真"), ("konnitiwa", "こんにちは")] {
        let mut session = LiveSession::new();
        type_ascii(&mut session, &lexicon, keys);
        let view = session.convert(&lexicon);
        assert!(
            view.candidates.iter().take(9).any(|item| item == expected),
            "{keys}: {:?}",
            view.candidates
        );
    }
}

#[test]
fn typo_collapse_covers_a_multi_segment_mistake_as_one_replacement() {
    let lexicon = typo_target_lexicon();
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "yapari");
    let view = live.convert(&lexicon);
    assert_eq!(view.segments.len(), 1);
    assert_eq!(view.segments[0].reading, "やぱり");
    assert!(
        view.candidates
            .iter()
            .take(9)
            .any(|item| item == "やっぱり")
    );
}

#[test]
fn valid_homophone_input_keeps_exact_conversion_ranks() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("ひほう", "秘宝", 1, 1, 1_000);
    lexicon.insert("ひほう", "秘法", 1, 1, 1_100);
    lexicon.insert("ひほう", "悲報", 1, 1, 1_200);
    lexicon.insert("ひぼう", "誹謗", 1, 1, 950);

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "hihou");
    let view = live.convert(&lexicon);
    assert_eq!(view.candidates[..3], ["秘宝", "秘法", "悲報"]);
    assert_eq!(view.display_text, "秘宝");
}

#[test]
fn coincidental_romaji_transposition_does_not_collapse_a_normal_sentence() {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface, cost) in [
        ("あしたは", "明日は", 4_000),
        ("あめ", "雨", 4_000),
        ("が", "が", 500),
        ("ふる", "フル", 1_000),
        ("め", "目", 100),
    ] {
        lexicon.insert(reading, surface, 1, 1, cost);
    }
    lexicon.set_segment_boundary(1, 1, true);

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "ashitahaamegafuru");
    let view = live.convert(&lexicon);
    assert_eq!(view.display_text, "明日は雨がフル");
    assert!(
        view.segments.len() > 1,
        "ordinary sentence collapsed: {:?}",
        view.segments
    );
    assert!(
        view.candidates
            .iter()
            .take(9)
            .all(|candidate| candidate != "明日は目がフル"),
        "coincidental typo rewrite is visible in the popup: {:?}",
        view.candidates
    );
}
