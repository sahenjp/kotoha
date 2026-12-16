use kotoha_core::{LiveSession, MemoryLexicon, SessionMode};

fn type_ascii(session: &mut LiveSession, lexicon: &MemoryLexicon, input: &str) {
    for ch in input.chars() {
        session.push_ascii(ch, lexicon);
    }
}

#[test]
fn symbol_and_emoji_readings_expose_builtin_candidates() {
    let lexicon = MemoryLexicon::new();
    for (reading, expected) in [
        ("・", &["・", "/", "／"][..]),
        ("きごう", &["記号", "→", "★", "♥"][..]),
        ("えもじ", &["絵文字", "😀", "😊", "👍"][..]),
        ("はーと", &["♥", "❤️", "ハート"][..]),
        ("やじるし", &["→", "←", "矢印"][..]),
        ("ほし", &["★", "☆", "星"][..]),
        ("えがお", &["😀", "😊", "笑顔"][..]),
    ] {
        let mut live = LiveSession::new();
        let view = live.push_kana(reading, &lexicon);
        assert_eq!(view.candidates[0], reading, "{reading}");
        for surface in expected {
            assert!(
                view.candidates.iter().any(|candidate| candidate == surface),
                "{reading} misses {surface}: {:?}",
                view.candidates
            );
        }
    }
}

#[test]
fn romaji_input_reaches_builtin_symbol_candidates() {
    let lexicon = MemoryLexicon::new();
    for (keys, reading, expected) in [
        ("kigou", "きごう", "記号"),
        ("emoji", "えもじ", "絵文字"),
        ("ha-to", "はーと", "♥"),
        ("yajirushi", "やじるし", "→"),
        ("hoshi", "ほし", "★"),
        ("egao", "えがお", "😀"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, keys);
        let view = live.view();
        assert_eq!(view.reading, reading, "{keys}");
        assert!(
            view.candidates
                .iter()
                .any(|candidate| candidate == expected),
            "{keys} misses {expected}: {:?}",
            view.candidates
        );
    }
}

#[test]
fn explicit_selection_cycles_through_builtin_candidates() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("えもじ", &lexicon);
    let selected = live.convert(&lexicon);
    assert_eq!(selected.mode, SessionMode::Selecting);
    assert_eq!(selected.display_text, "えもじ");
    assert_eq!(selected.candidates[0], "えもじ");

    let count = selected.candidates.len();
    for _ in 0..count {
        live.next_candidate();
    }
    assert_eq!(live.view().display_text, "えもじ");

    assert_eq!(live.next_candidate().display_text, "絵文字");
    assert_eq!(live.next_candidate().display_text, "😀");
    assert_eq!(live.prev_candidate().display_text, "絵文字");
    assert_eq!(live.prev_candidate().display_text, "えもじ");

    assert_eq!(live.next_candidate().display_text, "絵文字");
    let commit = live.commit();
    assert_eq!(commit.text, "絵文字");
    assert_eq!(commit.reading, "えもじ");
}

#[test]
fn fragmented_external_dictionary_still_offers_whole_builtin_candidates() {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface) in [("え", "絵"), ("も", "藻"), ("じ", "字")] {
        lexicon.insert(reading, surface, 1, 1, 0);
    }
    lexicon.set_segment_boundary(1, 1, true);

    let mut live = LiveSession::new();
    live.push_kana("えもじ", &lexicon);
    let view = live.convert(&lexicon);
    assert_eq!(view.display_text, "絵藻字");
    assert_eq!(view.segments.len(), 1);
    assert_eq!(view.segments[0].reading, "えもじ");
    assert_eq!(view.candidates[0], "絵藻字");
    assert_eq!(view.candidates[1], "絵文字");
    assert_eq!(view.candidates[2], "😀");
}

#[test]
fn external_dictionary_sentence_conversion_is_not_reordered_or_collapsed() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("きごう", "記号", 1, 1, 0);
    lexicon.insert("を", "を", 1, 1, 0);
    lexicon.insert("つかう", "使う", 1, 1, 0);
    lexicon.set_segment_boundary(1, 1, true);

    let mut live = LiveSession::new();
    let view = live.push_kana("きごうをつかう", &lexicon);
    assert_eq!(view.display_text, "記号を使う");
    assert_eq!(view.segments.len(), 3);
    assert_eq!(view.segments[0].reading, "きごう");
    assert_eq!(view.segments[0].surface, "記号");
    assert_eq!(view.candidates[0], "記号");
    assert!(view.candidates.iter().any(|candidate| candidate == "→"));
    assert!(
        view.segments
            .iter()
            .any(|segment| segment.surface == "使う"),
        "sentence segments were collapsed or reordered: {:?}",
        view.segments
    );
}
