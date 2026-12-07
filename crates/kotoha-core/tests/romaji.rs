use kotoha_core::{
    EnglishDetector, LiveSession, MemoryLexicon, hira_to_kata, kata_to_hira, romaji_to_hiragana,
    to_fullwidth, to_halfwidth,
};

#[test]
fn mozc_romaji_spellings_and_punctuation() {
    for (raw, kana) in [
        ("", ""),
        ("aiueo", "あいうえお"),
        ("ohayou", "おはよう"),
        ("sishi", "しし"),
        ("tichi", "ちち"),
        ("tutsu", "つつ"),
        ("hufu", "ふふ"),
        ("ziji", "じじ"),
        ("shasya", "しゃしゃ"),
        ("chatyacya", "ちゃちゃちゃ"),
        ("jajyazya", "じゃじゃじゃ"),
        ("shecheje", "しぇちぇじぇ"),
        ("kyougyuu", "きょうぎゅう"),
        ("dya", "ぢゃ"),
        ("nyu", "にゅ"),
        ("rye", "りぇ"),
        ("fafifefo", "ふぁふぃふぇふぉ"),
        ("vavivuvevo", "ゔぁゔぃゔゔぇゔぉ"),
        ("vya", "ゔゃ"),
        ("thidhi", "てぃでぃ"),
        ("t'yu", "てゅ"),
        ("d'u", "どぅ"),
        ("wiwe", "うぃうぇ"),
        ("wyiwye", "ゐゑ"),
        ("whawu", "うぁう"),
        ("qw", "qw"),
        ("kwa", "くぁ"),
        ("gwe", "ぐぇ"),
        ("tsi", "つぃ"),
        ("ltuxtultsu", "っっっ"),
        ("ltsuxtsu", "っっ"),
        ("laxixuxeloxwa", "ぁぃぅぇぉゎ"),
        ("lyalya", "ゃゃ"),
        ("xkaxke", "ヵヶ"),
        ("hwyu", "ふゅ"),
        ("gakkou", "がっこう"),
        ("kitte", "きって"),
        ("kissaten", "きっさてん"),
        ("matcha", "まっちゃ"),
        ("happyou", "はっぴょう"),
        ("n", "ん"),
        ("nn", "ん"),
        ("xn", "ん"),
        ("n'a", "んあ"),
        ("kanpai", "かんぱい"),
        ("kin'youbi", "きんようび"),
        ("konnnichiha", "こんにちは"),
        ("nihon", "にほん"),
        ("kanna", "かんあ"),
        ("[,.-]", "「、。ー」"),
        ("z/z.z,zhzjzkzlz-z[z]", "・…‥←↓↑→〜『』"),
        ("漢字🦀kana", "漢字🦀かな"),
        ("KANA", "かな"),
    ] {
        assert_eq!(romaji_to_hiragana(raw), kana, "{raw}");
    }
}

#[test]
fn mixed_detection_keeps_code_tokens_and_addresses_with_byte_offsets() {
    let words = [
        "camelCase",
        "snake_case",
        "UPPER_CASE",
        "SQL",
        "Rust",
        "str",
        "git",
        "http",
        "async",
        "cargo",
        "docker",
        "fn",
        "let",
        "pub",
        "const",
        "https://[::1]/x?q=1",
        "./src/main.rs",
        "C:\\src\\main.rs",
        "www.example.com",
        "you@example.com",
    ];
    let input = format!("かな {} nihon [kana]", words.join(" "));
    let detector = EnglishDetector;
    assert_eq!(
        detector
            .spans(&input)
            .iter()
            .map(|span| &input[span.clone()])
            .collect::<Vec<_>>(),
        words
    );
    assert!(!detector.is_english("sya"));
    assert!(!detector.is_english("にほん"));
    assert!(!detector.is_english("z/"));
    let input = "kana,[https://[::1]/x],kana";
    assert_eq!(&input[detector.spans(input)[0].clone()], "https://[::1]/x");
}

#[test]
fn live_mixed_input_retains_original_ascii_and_converts_neighboring_japanese() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("にほん", "日本", 1, 1, 0);
    lexicon.insert("かく", "書く", 1, 1, 0);

    let mut live = LiveSession::new();
    for ch in "nihon".chars() {
        live.push_ascii(ch, &lexicon);
    }
    assert_eq!(live.view().reading, "にほ");
    assert_eq!(live.view().pending_romaji, "n");
    live.push_kana("で", &lexicon);
    for ch in "camelCase".chars() {
        live.push_ascii(ch, &lexicon);
    }
    let mixed = live.push_kana("を", &lexicon);
    assert_eq!(mixed.reading, "にほんでcamelCaseを");
    assert_eq!(mixed.raw_ascii, "nihoncamelCase");
    assert_eq!(mixed.display_text, "日本でcamelCaseを");
    assert_eq!(mixed.segments[1].reading, "camelCase");
    for ch in "kaku".chars() {
        live.push_ascii(ch, &lexicon);
    }
    assert_eq!(live.commit().text, "日本でcamelCaseを書く");
}

#[test]
fn pending_romaji_flushes_on_convert_or_commit_and_recomposes_on_backspace() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("にほん", "日本", 1, 1, 0);
    let mut live = LiveSession::new();

    for ch in "nihon".chars() {
        live.push_ascii(ch, &lexicon);
    }
    let view = live.convert(&lexicon);
    assert_eq!(view.reading, "にほん");
    assert_eq!(view.pending_romaji, "");
    assert_eq!(view.display_text, "日本");
    assert_eq!(live.backspace(&lexicon).raw_ascii, "niho");
    live.push_ascii('n', &lexicon);
    let commit = live.commit();
    assert_eq!(commit.reading, "にほん");
    assert_eq!(commit.text, "にほん");

    for ch in "kk".chars() {
        live.push_ascii(ch, &lexicon);
    }
    assert_eq!(live.view().reading, "っ");
    assert_eq!(live.view().pending_romaji, "k");
    let view = live.backspace(&lexicon);
    assert_eq!(view.reading, "");
    assert_eq!(view.pending_romaji, "k");
    assert_eq!(live.commit().text, "k");
}

#[test]
fn kana_and_width_transforms_keep_diacritics_and_unmapped_characters() {
    let hira = "がぱゔゝゞゎ、ABC 🦀";
    let kata = "ガパヴヽヾヮ、ABC 🦀";
    assert_eq!(hira_to_kata(hira), kata);
    assert_eq!(kata_to_hira(kata), hira);
    assert_eq!(hira_to_kata("わ\u{3099}は\u{309a}"), "ヷパ");
    assert_eq!(
        kata_to_hira("ヷヸヹヺ"),
        "わ\u{3099}ゐ\u{3099}ゑ\u{3099}を\u{3099}"
    );

    let narrow = "Az09 ~! ｶﾞｯﾂﾎﾟｰｽﾞ｡ｳﾞﾜﾞｦﾞ🦀";
    let wide = "Ａｚ０９　～！　ガッツポーズ。ヴヷヺ🦀";
    assert_eq!(to_fullwidth(narrow), wide);
    assert_eq!(to_halfwidth(wide), narrow);
    assert_eq!(to_halfwidth("ひらがな漢字ヰ"), "ひらがな漢字ヰ");
}
