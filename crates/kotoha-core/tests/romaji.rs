use kotoha_core::{
    EnglishDetector, LiveSession, MemoryLexicon, RomajiOptions, hira_to_kata, kata_to_hira,
    romaji_to_hiragana, romaji_to_hiragana_with_options, to_fullwidth, to_halfwidth,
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
        ("!", "！"),
        ("koreha!", "これは！"),
        ("?", "？"),
        ("koreha?", "これは？"),
        ("3.14", "3.14"),
        ("1,000", "1,000"),
        ("2026.", "2026。"),
        ("www", "www"),
        ("ww", "ww"),
        ("namba", "なんば"),
        ("sempai", "せんぱい"),
        ("z/z.z,zhzjzkzlz-z[z]", "・…‥←↓↑→〜『』"),
        ("ジョン/スミス", "ジョン・スミス"),
        ("漢字🦀kana", "漢字🦀かな"),
        ("KANA", "KANA"),
    ] {
        assert_eq!(romaji_to_hiragana(raw), kana, "{raw}");
    }
}

#[test]
fn acronyms_keep_their_case_before_japanese_particles() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("の", "の", 1, 1, 0);
    lexicon.insert("へんかん", "変換", 1, 1, 0);
    for (raw, reading, surface) in [
        ("IMEno", "IMEの", "IMEの"),
        ("IMEnohenkan", "IMEのへんかん", "IMEの変換"),
        ("APIwo", "APIを", "APIを"),
        ("GitHubde", "GitHubで", "GitHubで"),
        ("GitHubnohenkan", "GitHubのへんかん", "GitHubの変換"),
        ("IMEnodesu", "IMEのです", "IMEのです"),
    ] {
        let mut live = LiveSession::new();
        for ch in raw.chars() {
            live.push_ascii(ch, &lexicon);
        }
        let view = live.convert(&lexicon);
        assert_eq!(view.reading, reading, "{raw}");
        assert_eq!(view.display_text, surface, "{raw}");
        assert_eq!(romaji_to_hiragana(raw), reading, "{raw}");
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
        "https://example.com/?a=!x",
        "./src/main.rs",
        "C:\\src\\main.rs",
        "www.example.com",
        "you@example.com",
        "you?tag@example.com",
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

#[test]
fn mixed_detection_splits_safe_tech_prefixes_before_japanese_romaji() {
    let detector = EnglishDetector;
    for (input, prefix, reading) in [
        ("gitdekomittosuru", "git", "gitでこみっとする"),
        ("rustdekonpairu", "rust", "rustでこんぱいる"),
        ("dockerdeugokasu", "docker", "dockerでうごかす"),
        ("fcitxdeugokasu", "fcitx", "fcitxでうごかす"),
        ("camelCasewo", "camelCase", "camelCaseを"),
        ("snake_casewo", "snake_case", "snake_caseを"),
        ("SQLde", "SQL", "SQLで"),
        ("VSCodewo", "VSCode", "VSCodeを"),
        ("HTTPServerde", "HTTPServer", "HTTPServerで"),
        (
            "https://example.comwo",
            "https://example.com",
            "https://example.comを",
        ),
        (
            "https://example.com/?a=!xwo",
            "https://example.com/?a=!x",
            "https://example.com/?a=!xを",
        ),
    ] {
        assert_eq!(
            detector
                .spans(input)
                .iter()
                .map(|span| &input[span.clone()])
                .collect::<Vec<_>>(),
            [prefix],
            "{input}"
        );

        let lexicon = MemoryLexicon::new();
        let mut live = LiveSession::new();
        for ch in input.chars() {
            live.push_ascii(ch, &lexicon);
        }
        let view = live.view();
        assert_eq!(view.reading, reading, "{input}");
        assert_eq!(view.pending_romaji, "", "{input}");
        assert_eq!(view.raw_ascii, input, "{input}");
    }
}

#[test]
fn mixed_detection_recognizes_complete_tech_tokens() {
    let detector = EnglishDetector;
    for token in [
        "git",
        "rust",
        "cargo",
        "docker",
        "http",
        "https",
        "api",
        "sql",
        "json",
        "yaml",
        "toml",
        "css",
        "html",
        "ssh",
        "npm",
        "bun",
        "uv",
        "cli",
        "ime",
        "llm",
        "gpu",
        "cpu",
        "ram",
        "vram",
        "async",
        "await",
        "const",
        "struct",
        "enum",
        "impl",
        "trait",
        "pub",
        "fn",
        "let",
        "mut",
        "linux",
        "wayland",
        "fcitx",
        "mozc",
        "zenz",
        "zenzai",
        "kotoha",
        "python",
        "typescript",
        "javascript",
        "github",
        "commit",
        "merge",
        "branch",
        "push",
        "pull",
        "rebase",
        "diff",
        "log",
        "test",
        "build",
        "debug",
        "release",
        "config",
        "server",
        "client",
        "error",
        "warn",
        "info",
        "true",
        "false",
        "null",
        "none",
        "some",
        "ok",
        "err",
        "todo",
        "fixme",
    ] {
        assert!(detector.is_english(token), "{token}");
    }
}

#[test]
fn mixed_detection_never_splits_plain_japanese_romaji_words() {
    let detector = EnglishDetector;
    for word in [
        "kyouhaiitenkidesu",
        "okonomiyaki",
        "nihongo",
        "arigatou",
        "tomodachi",
        "komittosuru",
        "fukushi",
        "kikai",
        "kanji",
        "henkan",
        "soreha",
        "koreha",
        "watashi",
        "anata",
        "imasu",
        "desu",
        "masu",
        "omoshiroi",
        "tenki",
        "sakura",
        "naruhodo",
        "konnichiwa",
        "shinkansen",
        "tokyoto",
        "komitto",
        "gakkou",
        "Kyou",
    ] {
        assert!(detector.spans(word).is_empty(), "{word}");
    }

    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    for ch in "Kyou".chars() {
        live.push_ascii(ch, &lexicon);
    }
    assert_eq!(live.view().reading, "きょう");
}

#[test]
fn mixed_detection_keeps_tech_prefix_stable_while_follower_is_incomplete() {
    let detector = EnglishDetector;
    for (input, prefix) in [
        ("gitd", "git"),
        ("gitde", "git"),
        ("rustd", "rust"),
        ("dockerd", "docker"),
    ] {
        assert_eq!(
            detector
                .spans(input)
                .iter()
                .map(|span| &input[span.clone()])
                .collect::<Vec<_>>(),
            [prefix],
            "{input}"
        );
    }
}

#[test]
fn mixed_detection_prefers_complete_structured_identifiers_over_partial_particles() {
    let detector = EnglishDetector;
    for word in ["snake_cases", "camelCases", "UPPERCASES"] {
        assert_eq!(
            detector
                .spans(word)
                .iter()
                .map(|span| &word[span.clone()])
                .collect::<Vec<_>>(),
            [word],
            "{word}"
        );
    }
}

#[test]
fn romaji_options_disable_numeric_punctuation_mb_mp_n_and_english_spans() {
    let options = RomajiOptions {
        numeric_punctuation: false,
        mb_mp_n: false,
        ..RomajiOptions::default()
    };
    assert_eq!(romaji_to_hiragana_with_options("3.14", options), "3。14");
    assert_eq!(romaji_to_hiragana_with_options("1,000", options), "1、000");
    assert_eq!(romaji_to_hiragana_with_options("namba", options), "なmば");

    let no_english = RomajiOptions {
        auto_english_mix: false,
        ..RomajiOptions::default()
    };
    assert_eq!(romaji_to_hiragana_with_options("KANA", no_english), "かな");
    assert!(!romaji_to_hiragana_with_options("GitHubで", no_english).contains("GitHub"));
}

#[test]
fn www_literal_controls_w_runs_before_vowels() {
    let literal = romaji_to_hiragana_with_options("wwwa", RomajiOptions::default());
    assert_eq!(literal, "wwwあ");
    let interpreted = romaji_to_hiragana_with_options(
        "wwwa",
        RomajiOptions {
            www_literal: false,
            ..RomajiOptions::default()
        },
    );
    assert_ne!(interpreted, literal);
}

#[test]
fn ascii_separators_preserve_a_following_particle() {
    let lexicon = MemoryLexicon::new();
    for separator in ['-', '/', ':', '.', '_'] {
        let mut live = LiveSession::new();
        for ch in format!("API{separator}no").chars() {
            live.push_ascii(ch, &lexicon);
        }
        assert_eq!(live.view().reading, format!("API{separator}の"));
        assert_eq!(live.commit().text, format!("API{separator}の"));
    }
}

#[test]
fn resolving_n_keeps_the_previous_preview_while_the_next_key_is_pending() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    for ch in "kyou".chars() {
        live.push_ascii(ch, &lexicon);
    }
    assert!(live.apply_neural_result(live.view().revision, "今日".into()));
    assert_eq!(live.push_ascii('n', &lexicon).display_text, "今日n");
    assert_eq!(live.push_ascii('k', &lexicon).display_text, "今日んk");
    assert_eq!(live.push_ascii('a', &lexicon).display_text, "きょうんか");
}

fn type_ascii(live: &mut LiveSession, lexicon: &MemoryLexicon, text: &str) {
    for ch in text.chars() {
        live.push_ascii(ch, lexicon);
    }
}

fn short_kana_regression_lexicon() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface) in [
        ("きた", "来た"),
        ("わたし", "私"),
        ("あした", "明日"),
        ("きょう", "今日"),
        ("あめ", "雨"),
        ("は", "は"),
        ("を", "を"),
        ("つかう", "使う"),
    ] {
        lexicon.insert(reading, surface, 1, 1, 0);
    }
    lexicon
}

#[test]
fn short_kana_readings_stay_literal_while_live_composing_and_commit_directly() {
    let lexicon = short_kana_regression_lexicon();
    for (typed, reading) in [
        ("a", "あ"),
        ("kita", "きた"),
        ("wata", "わた"),
        ("ashi", "あし"),
        ("watashi", "わたし"),
        ("ashita", "あした"),
        ("kyou", "きょう"),
        ("ame", "あめ"),
        ("IMEwo", "IMEを"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        let view = live.view();
        assert_eq!(
            view.mode,
            kotoha_core::SessionMode::LiveComposing,
            "{typed}"
        );
        assert_eq!(view.reading, reading, "{typed}");
        assert_eq!(view.display_text, reading, "{typed}");
        assert!(
            view.segments
                .iter()
                .all(|segment| segment.surface == segment.reading),
            "{typed}: {:?}",
            view.segments
        );
        assert_eq!(live.commit().text, reading, "{typed}");
    }

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "IME");
    live.push_kana("きた", &lexicon);
    let view = live.view();
    assert_eq!(view.reading, "IMEきた");
    assert_eq!(view.display_text, "IMEきた");
    assert_eq!(live.commit().text, "IMEきた");

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "kita");
    let view = live.move_cursor(-1, &lexicon);
    assert_eq!(view.display_text, "きた");
    assert_eq!(live.commit().text, "きた");
}

#[test]
fn short_kana_readings_convert_normally_after_space() {
    let lexicon = short_kana_regression_lexicon();
    for (typed, reading, converted) in [
        ("a", "あ", "あ"),
        ("kita", "きた", "来た"),
        ("wata", "わた", "わた"),
        ("ashi", "あし", "あし"),
        ("watashi", "わたし", "私"),
        ("ashita", "あした", "明日"),
        ("kyou", "きょう", "今日"),
        ("ame", "あめ", "雨"),
        ("IMEwo", "IMEを", "IMEを"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        assert_eq!(live.view().display_text, reading, "{typed}");
        let view = live.convert(&lexicon);
        assert_eq!(view.mode, kotoha_core::SessionMode::Selecting, "{typed}");
        assert_eq!(view.display_text, converted, "{typed}");
    }

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "IME");
    live.push_kana("きた", &lexicon);
    assert_eq!(live.view().display_text, "IMEきた");
    assert_eq!(live.convert(&lexicon).display_text, "IME来た");

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "kita");
    live.move_cursor(-1, &lexicon);
    assert_eq!(live.view().display_text, "きた");
    live.cursor_end(&lexicon);
    assert_eq!(live.convert(&lexicon).display_text, "来た");
}

#[test]
fn four_or_more_kana_readings_live_convert_normally() {
    let lexicon = short_kana_regression_lexicon();
    for (typed, reading, converted) in [
        ("watashiha", "わたしは", "私は"),
        ("kyouha", "きょうは", "今日は"),
        ("ashitano", "あしたの", "明日の"),
        ("IMEwotsukau", "IMEをつかう", "IMEを使う"),
        ("watashihaGitHub", "わたしはGitHub", "私はGitHub"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        let view = live.view();
        assert_eq!(
            view.mode,
            kotoha_core::SessionMode::LiveComposing,
            "{typed}"
        );
        assert_eq!(view.reading, reading, "{typed}");
        assert_eq!(view.display_text, converted, "{typed}");
    }
}

#[test]
fn ascii_backspace_retype_restores_the_original_english_token() {
    let lexicon = MemoryLexicon::new();
    for (typed, retyped, expected) in [
        ("API", "I", "API"),
        ("IME", "E", "IME"),
        ("API-", "-", "API-"),
        ("rust", "t", "rust"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        assert_eq!(live.view().reading, expected, "initial {typed}");
        let erased = live.backspace(&lexicon);
        assert_eq!(erased.reading, typed[..typed.len() - 1], "erased {typed}");
        for ch in retyped.chars() {
            live.push_ascii(ch, &lexicon);
        }
        assert_eq!(live.view().reading, expected, "retyped {typed}");
        assert_eq!(live.commit().text, expected, "committed {typed}");
    }
}

#[test]
fn mixed_ascii_words_and_japanese_followers_keep_latin_acronyms() {
    let lexicon = MemoryLexicon::new();
    for (typed, expected) in [
        ("asitanoMTGmadeni,READMEto", "あしたのMTGまでに、READMEと"),
        ("settei.jsonwonaosimasu.", "settei.jsonをなおします。"),
        ("jon/sumisu", "じょん・すみす"),
        ("/", "・"),
        ("///", "・・・"),
        ("watashi/", "わたし・"),
        ("/eiga", "・えいが"),
        ("a/", "あ・"),
        ("1/2", "1/2"),
        ("2026/12/17", "2026/12/17"),
        ("Rust/Go", "Rust/Go"),
        ("src/lib.rs", "src/lib.rs"),
        ("api/v1", "api/v1"),
        ("foo/bar.json", "foo/bar.json"),
        ("camelCase", "camelCase"),
        ("snake_case", "snake_case"),
        ("iPhone", "iPhone"),
        ("setTimeout", "setTimeout"),
        ("gitHub", "gitHub"),
        ("gitCommit", "gitCommit"),
        ("zhzjzkzl", "←↓↑→"),
        ("IMEwotsukau", "IMEをつかう"),
        ("GitHubdePR", "GitHubでPR"),
        ("APInoURL", "APIのURL"),
        ("APInoU", "APIのU"),
        ("APINoURL", "APINoURL"),
        ("GitHubdePR2", "GitHubでPR2"),
        ("APInoURL2", "APIのURL2"),
    ] {
        assert_eq!(romaji_to_hiragana(typed), expected, "{typed}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        assert_eq!(live.view().reading, expected, "{typed}");
        assert_eq!(live.commit().text, expected, "{typed}");
    }
}

#[test]
fn english_backspace_retype_keeps_the_whole_suffix_through_conversion() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "IMEwotsukau");
    assert_eq!(live.view().reading, "IMEをつかう");
    live.backspace(&lexicon);
    live.backspace(&lexicon);
    type_ascii(&mut live, &lexicon, "kau");
    assert_eq!(live.view().reading, "IMEをつかう");
    assert_eq!(live.convert(&lexicon).reading, "IMEをつかう");
    assert_eq!(live.commit().text, "IMEをつかう");
}

fn type_ascii_steps(
    live: &mut LiveSession,
    lexicon: &MemoryLexicon,
    text: &str,
) -> Vec<kotoha_core::SessionView> {
    text.chars()
        .map(|ch| live.push_ascii(ch, lexicon))
        .collect()
}

#[test]
fn ime_keystrokes_mode_preedit_backspace_retype_convert_and_commit() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("つかう", "使う", 1, 1, 0);
    lexicon.insert("かう", "買う", 1, 1, 0);

    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "IMEwotsukau");
    assert_eq!(steps.len(), "IMEwotsukau".len());
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.raw_ascii, "IMEwotsukau"[..index + 1]);
        assert_eq!(step.mode, kotoha_core::SessionMode::LiveComposing);
    }
    let typed = steps.last().expect("typed steps");
    assert_eq!(typed.reading, "IMEをつかう");
    assert_eq!(typed.display_text, "IMEを使う");
    let converted = live.convert(&lexicon);
    assert_eq!(converted.mode, kotoha_core::SessionMode::Selecting);
    assert_eq!(converted.display_text, "IMEを使う");
    assert_eq!(live.commit().text, "IMEを使う");

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "IMEwotsukau");
    for expected_raw in ["IMEwotsuka", "IMEwotsu", "IMEwo"] {
        let erased = live.backspace(&lexicon);
        assert_eq!(erased.raw_ascii, expected_raw);
        assert_eq!(erased.mode, kotoha_core::SessionMode::LiveComposing);
    }
    type_ascii(&mut live, &lexicon, "kau");
    let retyped = live.view();
    assert_eq!(retyped.raw_ascii, "IMEwokau");
    assert_eq!(retyped.reading, "IMEをかう");
    assert_eq!(retyped.display_text, "IMEをかう");
    let converted = live.convert(&lexicon);
    assert_eq!(converted.mode, kotoha_core::SessionMode::Selecting);
    assert_eq!(converted.display_text, "IMEを買う");
    assert_eq!(live.commit().text, "IMEを買う");
}

#[test]
fn chained_mixed_english_japanese_survives_additional_keystrokes() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("だす", "出す", 1, 1, 0);

    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "GitHubdePR");
    assert_eq!(steps.last().expect("typed").reading, "GitHubでPR");
    assert_eq!(steps.last().expect("typed").display_text, "GitHubでPR");
    let steps = type_ascii_steps(&mut live, &lexicon, "wodasu");
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(
            step.raw_ascii,
            format!("GitHubdePR{}", &"wodasu"[..index + 1])
        );
    }
    let typed = steps.last().expect("typed");
    assert_eq!(typed.reading, "GitHubでPRをだす");
    let converted = live.convert(&lexicon);
    assert_eq!(converted.mode, kotoha_core::SessionMode::Selecting);
    assert_eq!(converted.display_text, "GitHubでPRを出す");
    assert_eq!(live.commit().text, "GitHubでPRを出す");

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "APInoURL");
    assert_eq!(live.view().reading, "APIのURL");
    type_ascii(&mut live, &lexicon, "wo");
    assert_eq!(live.view().raw_ascii, "APInoURLwo");
    assert_eq!(live.view().reading, "APIのURLを");
    let erased = live.backspace(&lexicon);
    assert_eq!(erased.raw_ascii, "APInoURL");
    assert_eq!(erased.reading, "APIのURL");
    type_ascii(&mut live, &lexicon, "wo");
    assert_eq!(live.view().raw_ascii, "APInoURLwo");
    assert_eq!(live.view().reading, "APIのURLを");
    assert_eq!(live.commit().text, "APIのURLを");
}

#[test]
fn kita_keystrokes_convert_backspace_retype_and_commit() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("きた", "来た", 1, 1, 0);
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "kita");
    let typed = steps.last().expect("typed");
    assert_eq!(typed.mode, kotoha_core::SessionMode::LiveComposing);
    assert_eq!(typed.reading, "きた");
    assert_eq!(typed.display_text, "きた");
    let converted = live.convert(&lexicon);
    assert_eq!(converted.mode, kotoha_core::SessionMode::Selecting);
    assert_eq!(converted.display_text, "来た");

    let erased = live.backspace(&lexicon);
    assert_eq!(erased.mode, kotoha_core::SessionMode::LiveComposing);
    assert_eq!(erased.raw_ascii, "ki");
    assert_eq!(erased.reading, "き");
    type_ascii(&mut live, &lexicon, "ta");
    assert_eq!(live.view().raw_ascii, "kita");
    assert_eq!(live.view().reading, "きた");
    assert_eq!(live.convert(&lexicon).display_text, "来た");
    assert_eq!(live.commit().text, "来た");
}

#[test]
fn chained_mixed_detection_reports_separate_english_spans() {
    let detector = EnglishDetector;
    for (input, expected) in [
        ("GitHubdePRwodasu", vec!["GitHub", "PR"]),
        ("APInoURLwo", vec!["API", "URL"]),
        ("OShaLinux", vec!["OS", "Linux"]),
        ("VSCode", vec!["VSCode"]),
        ("A/Btesuto", vec!["A/B"]),
    ] {
        assert_eq!(
            detector
                .spans(input)
                .iter()
                .map(|span| &input[span.clone()])
                .collect::<Vec<_>>(),
            expected,
            "{input}"
        );
    }
}

#[test]
fn english_words_paths_and_wrappers_survive_keystroke_by_keystroke_input() {
    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("VSCode", "VSCode"),
        ("MyNode", "MyNode"),
        ("OShaLinux", "OSはLinux"),
        ("A/Btesuto", "A/Bてすと"),
        ("foo/barwo", "foo/barを"),
        ("v1.2.3de", "v1.2.3で"),
        ("foo_bar_123wo", "foo_bar_123を"),
        ("(IME)wo", "(IME)を"),
        ("[API]de", "「API」で"),
    ] {
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        for (index, step) in steps.iter().enumerate() {
            assert_eq!(step.raw_ascii, input[..index + 1], "{input} step {index}");
        }
        let typed = steps.last().expect("nonempty input");
        assert_eq!(typed.reading, expected, "{input}");
        assert_eq!(typed.display_text, expected, "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "GitHubde");
    assert_eq!(live.view().reading, "GitHubで");
    assert_eq!(live.backspace(&lexicon).raw_ascii, "GitHub");
    assert_eq!(live.backspace(&lexicon).raw_ascii, "GitHu");
    type_ascii(&mut live, &lexicon, "ni");
    assert_eq!(live.view().raw_ascii, "GitHuni");
    assert_eq!(live.view().reading, "GitHuni");
    assert_eq!(live.commit().text, "GitHuni");
}

#[test]
fn lowercase_tech_chains_after_particles_stay_stable_keystroke_by_keystroke() {
    let detector = EnglishDetector;
    for (input, expected_spans, reading, stable_prefix) in [
        (
            "githubnipush",
            vec!["github", "push"],
            "githubにpush",
            "githubにpush",
        ),
        (
            "githubnipushshimasu",
            vec!["github", "push"],
            "githubにpushします",
            "githubにpush",
        ),
        (
            "GitHubnipushshimasu",
            vec!["GitHub", "push"],
            "GitHubにpushします",
            "GitHubにpush",
        ),
        (
            "githubnipushsuru",
            vec!["github", "push"],
            "githubにpushする",
            "githubにpush",
        ),
        (
            "githubdecommitshimasu",
            vec!["github", "commit"],
            "githubでcommitします",
            "githubでcommit",
        ),
        (
            "gitdepushshimasu",
            vec!["git", "push"],
            "gitでpushします",
            "gitでpush",
        ),
    ] {
        assert_eq!(
            detector
                .spans(input)
                .iter()
                .map(|span| &input[span.clone()])
                .collect::<Vec<_>>(),
            expected_spans,
            "{input}"
        );
        if input == "githubnipushshimasu" {
            assert_eq!(
                detector
                    .spans("githubnipushs")
                    .iter()
                    .map(|span| &"githubnipushs"[span.clone()])
                    .collect::<Vec<_>>(),
                vec!["github", "push"]
            );
        }
        let lexicon = MemoryLexicon::new();
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_eq!(steps.last().expect("typed").reading, reading, "{input}");
        assert_eq!(
            steps.last().expect("typed").display_text,
            reading,
            "{input}"
        );
        for (index, step) in steps.iter().enumerate() {
            assert_eq!(step.raw_ascii, input[..index + 1], "{input} step {index}");
        }
        assert_reading_prefix_retained(&steps, stable_prefix);
    }

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("の", "の", 1, 1, 0);
    lexicon.insert("まいにち", "毎日", 1, 1, 0);
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "nomainichi");
    assert_eq!(live.view().reading, "のまいにち");
    assert_eq!(live.convert(&lexicon).display_text, "の毎日");
    assert!(detector.spans("nomainichi").is_empty());
}

fn assert_reading_prefix_retained(steps: &[kotoha_core::SessionView], prefix: &str) {
    let first = steps
        .iter()
        .position(|step| step.reading.starts_with(prefix))
        .unwrap_or_else(|| panic!("{prefix} never appeared"));
    for (index, step) in steps.iter().enumerate().skip(first + 1) {
        assert!(
            step.reading.starts_with(prefix),
            "lost {prefix} at step {}: {:?}",
            index + 1,
            step.reading
        );
    }
}

#[test]
fn structured_identifiers_accept_non_w_particles_only_after_complete_subwords() {
    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("VSCodede", "VSCodeで"),
        ("VSCodeha", "VSCodeは"),
        ("VSCodega", "VSCodeが"),
        ("VSCodeni", "VSCodeに"),
        ("VSCodekara", "VSCodeから"),
        ("MyNodede", "MyNodeで"),
        ("camelCasede", "camelCaseで"),
        ("snake_casede", "snake_caseで"),
        ("snake_caseha", "snake_caseは"),
        ("iPhonede", "iPhoneで"),
        ("HTMLEncodede", "HTMLEncodeで"),
        ("MyIncludede", "MyIncludeで"),
        ("MyUnicodede", "MyUnicodeで"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_eq!(steps.len(), input.len(), "{input}");
        let typed = steps.last().expect("nonempty input");
        assert_eq!(typed.reading, expected, "{input}");
        assert_eq!(typed.pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    for input in [
        "VSCode",
        "MyNode",
        "GitHuni",
        "iPhone",
        "HTMLEncode",
        "MyInclude",
        "MyUnicode",
    ] {
        assert_eq!(romaji_to_hiragana(input), input, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, input, "{input}");
        assert_eq!(live.commit().text, input, "{input}");
    }
}

#[test]
fn structured_follower_cuts_do_not_shadow_complete_particles_during_keystrokes() {
    let lexicon = MemoryLexicon::new();
    for (input, converted_prefix, expected) in [
        ("VSCodewotsukau", "VSCodeを", "VSCodeをつかう"),
        ("GitHubwotsukau", "GitHubを", "GitHubをつかう"),
    ] {
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_reading_prefix_retained(&steps, converted_prefix);
        let typed = steps.last().expect("nonempty input");
        assert_eq!(typed.reading, expected, "{input}");
        assert_eq!(typed.pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "VSCoded");
    assert_eq!(steps.last().expect("typed").reading, "VSCoded");
    assert_eq!(live.commit().text, "VSCoded");
}

#[test]
fn filename_extensions_stay_stable_before_and_after_japanese_particles() {
    let lexicon = MemoryLexicon::new();
    for (input, prefix, expected) in [
        ("README.mdwo", "README.md", "README.mdを"),
        ("Node.jsde", "Node.js", "Node.jsで"),
        ("App.pyde", "App.py", "App.pyで"),
        ("Cargo.tomlwo", "Cargo.toml", "Cargo.tomlを"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_reading_prefix_retained(&steps, prefix);
        let typed = steps.last().expect("nonempty input");
        assert_eq!(typed.reading, expected, "{input}");
        assert_eq!(typed.pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    for (input, prefix, pending) in [
        ("Node.jsd", "Node.js", "d"),
        ("App.pyd", "App.py", "d"),
        ("README.mdw", "README.md", "w"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        let view = live.view();
        assert_eq!(view.reading, prefix, "{input}");
        assert_eq!(view.pending_romaji, pending, "{input}");
        assert_eq!(view.display_text, input, "{input}");
    }
}

#[test]
fn digit_uppercase_code_and_unit_tokens_stay_ascii_before_particles() {
    let detector = EnglishDetector;
    for token in ["3D", "2D", "4K", "5G"] {
        assert!(detector.is_english(token), "{token}");
    }

    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("3Dwo", "3Dを"),
        ("2Dwo", "2Dを"),
        ("4Kde", "4Kで"),
        ("5Gha", "5Gは"),
        ("v2wo", "v2を"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_eq!(steps.last().expect("typed").reading, expected, "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }
    assert_eq!(romaji_to_hiragana("1000en"), "1000えん");
}

#[test]
fn japanese_prefixes_survive_the_first_uppercase_english_keystroke() {
    let lexicon = MemoryLexicon::new();
    for (input, retained_prefix, expected) in [
        ("korehaAPI", "これは", "これはAPI"),
        ("watashihaGitHub", "わたしは", "わたしはGitHub"),
        ("nihongotoRust", "にほんご", "にほんごとRust"),
        ("atodePRwo", "あとで", "あとでPRを"),
        ("asitanoMTGmadeni", "あしたの", "あしたのMTGまでに"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_reading_prefix_retained(&steps, retained_prefix);
        assert_eq!(steps.last().expect("typed").reading, expected, "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    for (input, expected) in [
        ("korehaA", "これはA"),
        ("atodeP", "あとでP"),
        ("asitanoM", "あしたのM"),
        ("watashihaG", "わたしはG"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, expected, "{input}");
    }

    assert_eq!(romaji_to_hiragana("korehaAnata"), "これはあなた");
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "korehaAnata");
    assert_reading_prefix_retained(&steps, "これは");
    assert_eq!(steps.last().expect("typed").reading, "これはあなた");

    for input in [
        "nodeApp",
        "baseDir",
        "setTimeout",
        "camelCase",
        "encodeURI",
        "decodeURIComponent",
    ] {
        assert_eq!(romaji_to_hiragana(input), input, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, input, "{input}");
    }
    assert_eq!(romaji_to_hiragana("Kyou"), "きょう");
}

#[test]
fn vowel_ending_tech_words_split_only_at_unambiguous_particles() {
    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("apide", "apiで"),
        ("apiwo", "apiを"),
        ("cpuwo", "cpuを"),
        ("gpuwo", "gpuを"),
        ("cliwo", "cliを"),
        ("cargode", "cargoで"),
    ] {
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_eq!(steps.last().expect("typed").reading, expected, "{input}");
        assert_eq!(steps.last().expect("typed").pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }

    let detector = EnglishDetector;
    for (input, expected) in [
        ("kotohamo", "ことはも"),
        ("todomaru", "とどまる"),
        ("usete", "うせて"),
    ] {
        assert!(detector.spans(input).is_empty(), "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, expected, "{input}");
    }
}

fn assert_mixed_typing(input: &str, expected: &str, stable_prefix: Option<&str>) {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, input);
    assert_eq!(steps.len(), input.len(), "{input}");
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.raw_ascii, input[..index + 1], "{input} step {index}");
        assert_eq!(
            step.mode,
            kotoha_core::SessionMode::LiveComposing,
            "{input} step {index}"
        );
    }
    let typed = steps.last().expect("nonempty input");
    assert_eq!(typed.reading, expected, "{input}");
    assert_eq!(typed.pending_romaji, "", "{input}");
    assert_eq!(typed.display_text, expected, "{input}");
    if let Some(prefix) = stable_prefix {
        assert_reading_prefix_retained(&steps, prefix);
    }
    assert_eq!(live.commit().text, expected, "{input}");
}

fn spans_of(input: &str) -> Vec<&str> {
    EnglishDetector
        .spans(input)
        .iter()
        .map(|span| &input[span.clone()])
        .collect()
}

#[test]
fn repeated_particles_do_not_absorb_an_unlisted_english_word() {
    let input = format!("saikin{}slackdekensaku", "ha".repeat(10));
    assert_eq!(spans_of(&input), ["slack"]);
}

#[test]
fn lowercase_english_survives_inside_japanese_sentences() {
    for (input, english, reading, stable_prefix) in [
        (
            "saikinhagoogledekensaku",
            "google",
            "さいきんはgoogleでけんさく",
            "さいきんはgoogleで",
        ),
        (
            "saikingithubdekoushin",
            "github",
            "さいきんgithubでこうしん",
            "さいきんgithubで",
        ),
        (
            "saikinhachromedekensaku",
            "chrome",
            "さいきんはchromeでけんさく",
            "さいきんはchromeで",
        ),
        (
            "atodeslackdekensaku",
            "slack",
            "あとでslackでけんさく",
            "あとでslackで",
        ),
        (
            "saikinslackdekoushin",
            "slack",
            "さいきんslackでこうしん",
            "さいきんslackで",
        ),
    ] {
        assert_eq!(spans_of(input), [english], "{input}");
        let lexicon = MemoryLexicon::new();
        let mut live = LiveSession::new();
        let steps = type_ascii_steps(&mut live, &lexicon, input);
        assert_eq!(steps.len(), input.len(), "{input}");
        for (index, step) in steps.iter().enumerate() {
            assert_eq!(step.raw_ascii, input[..index + 1], "{input} step {index}");
        }
        let typed = steps.last().expect("typed");
        let pending_n = input.ends_with('n');
        let live_reading = if pending_n {
            reading.strip_suffix('ん').expect("reading ends in ん")
        } else {
            reading
        };
        assert_eq!(typed.reading, live_reading, "{input}");
        assert_eq!(
            typed.pending_romaji,
            if pending_n { "n" } else { "" },
            "{input}"
        );
        if matches!(english, "google" | "github") {
            let english_end = input.find(english).expect("english") + english.len();
            assert_eq!(
                steps[english_end - 1].reading,
                stable_prefix.strip_suffix('で').expect("stable prefix"),
                "{input} through {english}"
            );
        }
        assert_reading_prefix_retained(&steps, stable_prefix);
        assert_eq!(live.commit().text, reading, "{input}");
    }

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("さいきん", "最近", 1, 1, 0);
    lexicon.insert("けんさく", "検索", 1, 1, 0);
    lexicon.insert("こうしん", "更新", 1, 1, 0);
    for (input, converted) in [
        ("saikinhagoogledekensaku", "最近はgoogleで検索"),
        ("saikingithubdekoushin", "最近githubで更新"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.convert(&lexicon).display_text, converted, "{input}");
        assert_eq!(live.commit().text, converted, "{input}");
    }
}

#[test]
fn lowercase_tech_words_survive_kunrei_and_polite_followers() {
    for (input, expected, stable_prefix) in [
        ("githubnipushsi", "githubにpushし", "githubにpush"),
        ("githubnipushsita", "githubにpushした", "githubにpush"),
        ("githubnipushsite", "githubにpushして", "githubにpush"),
    ] {
        assert_eq!(spans_of(input), ["github", "push"], "{input}");
        assert_mixed_typing(input, expected, Some(stable_prefix));
    }
}

#[test]
fn japanese_prefixes_split_before_lowercase_tech_words() {
    for (input, expected, stable_prefix) in [
        ("degithubnipushsi", "でgithubにpushし", "でgithubにpush"),
        (
            "korewogithubnipushsita",
            "これをgithubにpushした",
            "これをgithubにpush",
        ),
        (
            "kyouhagithubnipushshita",
            "きょうはgithubにpushした",
            "きょうはgithubにpush",
        ),
        ("atodegitdecommit", "あとでgitでcommit", "あとでgitで"),
        ("watashihapushsita", "わたしはpushした", "わたしはpush"),
        ("sorewopushsuru", "それをpushする", "それをpush"),
    ] {
        assert_mixed_typing(input, expected, Some(stable_prefix));
    }
}

#[test]
fn tech_words_split_before_postpositions_and_verbs() {
    for (input, expected, spans, stable_prefix) in [
        ("githubhe", "githubへ", ["github"], Some("github")),
        ("githubyori", "githubより", ["github"], None),
        ("githubsae", "githubさえ", ["github"], Some("github")),
        ("githubsika", "githubしか", ["github"], Some("github")),
        ("githubmitai", "githubみたい", ["github"], Some("github")),
        ("githubtati", "githubたち", ["github"], Some("github")),
        ("rustwotukau", "rustをつかう", ["rust"], Some("rust")),
        ("rustdetukuru", "rustでつくる", ["rust"], Some("rust")),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
        assert_mixed_typing(input, expected, stable_prefix);
    }
}

#[test]
fn tech_heads_beat_uppercase_tails_and_cluster_suffixes() {
    for (input, expected, spans, stable_prefix) in [
        ("apinoURL", "apiのURL", &["api", "URL"][..], Some("api")),
        ("imenoURL", "imeのURL", &["ime", "URL"][..], Some("ime")),
        (
            "chromewokidou",
            "chromeをきどう",
            &["chrome"][..],
            Some("chrome"),
        ),
        ("scrollwo", "scrollを", &["scroll"][..], Some("scroll")),
        (
            "scriptdekaku",
            "scriptでかく",
            &["script"][..],
            Some("script"),
        ),
        (
            "threadwomawasu",
            "threadをまわす",
            &["thread"][..],
            Some("thread"),
        ),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
        assert_mixed_typing(input, expected, stable_prefix);
    }

    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("きどう", "起動", 1, 1, 0);
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "chromewokidou");
    let view = live.view();
    assert_eq!(view.reading, "chromeをきどう");
    assert_eq!(view.display_text, "chromeを起動");
    assert_eq!(live.commit().text, "chromeを起動");
}

#[test]
fn tech_word_particles_chain_into_a_second_english_word() {
    for (input, expected, spans, stable_prefix) in [
        (
            "pythondewrite",
            "pythonでwrite",
            ["python", "write"],
            Some("pythonで"),
        ),
        (
            "branchwocheckout",
            "branchをcheckout",
            ["branch", "checkout"],
            Some("branchを"),
        ),
        ("linuxnokernel", "linuxのkernel", ["linux", "kernel"], None),
        (
            "githubnoissue",
            "githubのissue",
            ["github", "issue"],
            Some("github"),
        ),
        ("prwomerge", "prをmerge", ["pr", "merge"], Some("pr")),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
        assert_mixed_typing(input, expected, stable_prefix);
    }
}

#[test]
fn english_stems_and_plain_japanese_words_are_never_split() {
    // `main`, `some`, `test`, `rust` and `push` must never detach from an
    // English stem, and `node` is Japanese `ので`, not a tech word.
    for (word, forbidden) in [
        ("maintenance", "main"),
        ("sometime", "some"),
        ("rusty", "rust"),
        ("pushy", "push"),
        ("testy", "test"),
        ("testing", "test"),
        ("nomainichi", "main"),
        ("okonomiyaki", "ok"),
        ("nodewokidou", "node"),
    ] {
        assert!(spans_of(word).is_empty(), "{word}");
        let lexicon = MemoryLexicon::new();
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, word);
        assert!(
            !live.commit().text.to_ascii_lowercase().contains(forbidden),
            "{word} kept {forbidden} as ASCII"
        );
    }

    assert!(!EnglishDetector.is_english("node"));
    assert!(!EnglishDetector.is_english("code"));

    // A particle-shaped tail may split, but the committed text stays ASCII.
    assert_eq!(spans_of("tests"), ["test"]);
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "tests");
    assert_eq!(live.commit().text, "tests");

    for (word, reading) in [
        ("nodewokidou", "のでをきどう"),
        ("nomainichi", "のまいにち"),
        ("okonomiyaki", "おこのみやき"),
        ("kotohamo", "ことはも"),
        ("todomaru", "とどまる"),
        ("usete", "うせて"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, word);
        assert_eq!(live.view().reading, reading, "{word}");
        assert_eq!(live.commit().text, reading, "{word}");
    }
}

#[test]
fn kunrei_si_follower_splits_and_ka_ya_never_end_a_prefix() {
    // A bare `si` is a complete し follower, so a cluster-tech head and a
    // known tech head both hand off to kana before an English tail.
    for (input, expected, spans, stable_prefix) in [
        ("chromesi", "chromeし", &["chrome"][..], Some("chrome")),
        (
            "pythonsiwrite",
            "pythonしwrite",
            &["python", "write"][..],
            Some("pythonし"),
        ),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
        assert_mixed_typing(input, expected, stable_prefix);
    }

    // `ka` and `ya` are listing particles, not prefix endings: native かぎ…/
    // やぎ… words stay whole instead of reading as `かgit…`/`やgit…`.
    let lexicon = MemoryLexicon::new();
    for (word, reading) in [
        ("kagitsuru", "かぎつる"),
        ("kagitsuketa", "かぎつけた"),
        ("yagitsuru", "やぎつる"),
    ] {
        assert!(spans_of(word).is_empty(), "{word}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, word);
        assert_eq!(live.view().reading, reading, "{word}");
        assert_eq!(live.commit().text, reading, "{word}");
    }
}

#[test]
fn lowercase_hyphenated_romaji_converts_to_kana() {
    for (input, reading, katakana, stable_prefix) in [
        ("ime-ji", "いめーじ", "イメージ", None),
        ("ime-zi", "いめーじ", "イメージ", None),
        ("ime-jishita", "いめーじした", "イメージシタ", None),
        (
            "ime-jiwotsukuru",
            "いめーじをつくる",
            "イメージヲツクル",
            None,
        ),
        ("api-ru", "あぴーる", "アピール", None),
        ("api-ruwo", "あぴーるを", "アピールヲ", None),
        // A trailing chōonpu is a word character, not an empty part.
        ("ime-ji-", "いめーじー", "イメージー", None),
        ("api-ru-", "あぴーるー", "アピールー", None),
        (
            "info-me-sho-",
            "いんふぉーめーしょー",
            "インフォーメーショー",
            None,
        ),
    ] {
        assert!(spans_of(input).is_empty(), "{input}");
        assert_eq!(romaji_to_hiragana(input), reading, "{input}");
        assert_eq!(
            hira_to_kata(&romaji_to_hiragana(input)),
            katakana,
            "{input}"
        );
        assert_mixed_typing(input, reading, stable_prefix);
    }

    // The trailing `n` of `shon` stays pending until the commit flushes it.
    assert!(spans_of("info-me-shon").is_empty());
    assert_eq!(romaji_to_hiragana("info-me-shon"), "いんふぉーめーしょん");
    assert_eq!(hira_to_kata("いんふぉーめーしょん"), "インフォーメーション");
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "info-me-shon");
    let view = live.view();
    assert_eq!(view.reading, "いんふぉーめーしょ");
    assert_eq!(view.pending_romaji, "n");
    assert_eq!(live.commit().text, "いんふぉーめーしょん");

    // A partial tail keeps the token ASCII, and the whole token turns into
    // kana once the tail is romaji of its own.
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "ime-");
    assert_eq!(live.view().reading, "ime-");
    type_ascii(&mut live, &lexicon, "j");
    assert_eq!(live.view().reading, "ime-j");
    type_ascii(&mut live, &lexicon, "i");
    assert_eq!(live.view().reading, "いめーじ");
    assert_eq!(live.commit().text, "いめーじ");
}

#[test]
fn punctuation_and_digits_around_hyphenated_romaji_convert_to_kana() {
    let lexicon = MemoryLexicon::new();
    for (input, reading, katakana) in [
        ("ime-ji.", "いめーじ。", "イメージ。"),
        ("ime-ji!", "いめーじ！", "イメージ！"),
        ("ime-ji?", "いめーじ？", "イメージ？"),
        ("(ime-ji)", "(いめーじ)", "(イメージ)"),
        ("ime-ji123", "いめーじ123", "イメージ123"),
        ("api-ru!", "あぴーる！", "アピール！"),
        (
            "info-me-shon.",
            "いんふぉーめーしょん。",
            "インフォーメーション。",
        ),
    ] {
        // No ASCII span may survive: `ime-` would otherwise eat the word.
        assert!(spans_of(input).is_empty(), "{input}");
        assert_eq!(romaji_to_hiragana(input), reading, "{input}");
        assert_eq!(
            hira_to_kata(&romaji_to_hiragana(input)),
            katakana,
            "{input}"
        );
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, reading, "{input}");
        assert_eq!(live.view().pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, reading, "{input}");
    }

    // Addresses, acronyms, and ASCII compounds keep their literal spelling.
    for (input, spans, expected) in [
        ("ime-ji.com", &["ime-ji.com"][..], "ime-ji.com"),
        ("API-123", &["API-"][..], "API-123"),
        ("UTF-8", &["UTF-"][..], "UTF-8"),
        ("API2.0!?", &["API2."][..], "API2.0！？"),
        ("kotoha-core.", &["kotoha-core"][..], "kotoha-core。"),
        ("git-flow.", &["git-flow"][..], "git-flow。"),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, expected, "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }
}

#[test]
fn hyphenated_ascii_tokens_stay_literal() {
    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("API-no", "API-の"),
        ("IME-no", "IME-の"),
        ("API-", "API-"),
        ("API-123", "API-123"),
        ("UTF-8", "UTF-8"),
        ("git-no", "git-の"),
        ("rust-no", "rust-の"),
        ("git-flow", "git-flow"),
        ("rust-lang", "rust-lang"),
        ("kotoha-core", "kotoha-core"),
        ("api-cli", "api-cli"),
        ("api-git", "api-git"),
        // A trailing chōonpu never turns an ASCII compound into kana.
        ("api-", "api-"),
        ("git-flow-", "git-flow-"),
        ("kotoha-core-", "kotoha-core-"),
    ] {
        assert_eq!(romaji_to_hiragana(input), expected, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, expected, "{input}");
        assert_eq!(live.view().pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }
}

#[test]
fn plain_japanese_words_never_split_at_digraph_kana_or_bun() {
    let lexicon = MemoryLexicon::new();
    for (input, reading) in [
        ("machi", "まち"),
        ("machigai", "まちがい"),
        ("machiawase", "まちあわせ"),
        ("oshiete", "おしえて"),
        ("oshaberi", "おしゃべり"),
        ("bunshi", "ぶんし"),
        ("bunsi", "ぶんし"),
        ("bunka", "ぶんか"),
        ("bunde", "ぶんで"),
        ("bunmade", "ぶんまで"),
        ("bungaku", "ぶんがく"),
        ("okashi", "おかし"),
        ("ramune", "らむね"),
    ] {
        assert!(spans_of(input).is_empty(), "{input}");
        assert_eq!(romaji_to_hiragana(input), reading, "{input}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, reading, "{input}");
        assert_eq!(live.view().pending_romaji, "", "{input}");
        assert_eq!(live.commit().text, reading, "{input}");
    }

    // Standalone technical tokens stay ASCII even though the prefix reads as
    // Japanese romaji, so `bun` is a runtime rather than ぶん.
    for word in ["bun", "mac", "os", "ok", "ng", "pc", "win"] {
        assert!(EnglishDetector.is_english(word), "{word}");
        assert_eq!(spans_of(word), [word], "{word}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, word);
        assert_eq!(live.view().reading, word, "{word}");
        assert_eq!(live.commit().text, word, "{word}");
    }

    // An uppercase acronym keeps its mixed-case split before は.
    assert_eq!(spans_of("OShaLinux"), ["OS", "Linux"]);
    let mut live = LiveSession::new();
    type_ascii(&mut live, &lexicon, "OShaLinux");
    assert_eq!(live.view().reading, "OSはLinux");
    assert_eq!(live.commit().text, "OSはLinux");
}

#[test]
fn hyphen_and_digraph_changes_keep_the_mixed_detection_regressions() {
    for (input, spans) in [
        ("githubnipushsi", &["github", "push"][..]),
        ("degithubnipushsi", &["github", "push"][..]),
        ("IMEwotsukau", &["IME"][..]),
        ("GitHubdePR", &["GitHub", "PR"][..]),
        ("APInoURL", &["API", "URL"][..]),
        ("chromewokidou", &["chrome"][..]),
        ("pythondewrite", &["python", "write"][..]),
    ] {
        assert_eq!(spans_of(input), spans, "{input}");
    }

    // `romaji_to_hiragana` only mixes on uppercase or separators, so the
    // lowercase mixed cases are checked through the live session.
    let lexicon = MemoryLexicon::new();
    for (input, expected) in [
        ("githubnipushsi", "githubにpushし"),
        ("degithubnipushsi", "でgithubにpushし"),
        ("IMEwotsukau", "IMEをつかう"),
        ("GitHubdePR", "GitHubでPR"),
        ("APInoURL", "APIのURL"),
        ("chromewokidou", "chromeをきどう"),
        ("pythondewrite", "pythonでwrite"),
    ] {
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, input);
        assert_eq!(live.view().reading, expected, "{input}");
        assert_eq!(live.commit().text, expected, "{input}");
    }
}

#[test]
fn japanese_sentences_do_not_switch_to_english_mid_word() {
    for (raw, expected, start) in [
        ("kisotekinabubunwo", "きそてきなぶぶんを", "kisoteki"),
        ("anime", "あにめ", "ani"),
        ("jibunwo", "じぶんを", "jibu"),
        ("nikaimedesu", "にかいめです", "nikai"),
        ("isura-muz/yudaya", "いすらーむ・ゆだや", "isura-muz/"),
        ("z/z/z/sukoshi", "・・・すこし", "z/"),
        (
            "taipuz/o-namentoz/banana",
            "たいぷ・おーなめんと・ばなな",
            "taipuz/",
        ),
        ("oshareganigate", "おしゃれがにがて", "osha"),
        (
            "bungakushouwotorimashita",
            "ぶんがくしょうをとりました",
            "bunga",
        ),
        ("ime-jiwokaeru", "いめーじをかえる", "ime-ji"),
        (
            "ongakuz/eigawotanoshimu",
            "おんがく・えいがをたのしむ",
            "ongakuz/",
        ),
    ] {
        for end in start.len()..=raw.len() {
            let prefix = &raw[..end];
            assert!(spans_of(prefix).is_empty(), "{prefix}");
        }
        assert_eq!(romaji_to_hiragana(raw), expected, "{raw}");
        assert_mixed_typing(raw, expected, None);
    }
    for (raw, expected) in [
        ("sagasundazz/z/z/!", "さがすんだっ・・・！"),
        ("[eiga]z/[anime]?", "「えいが」・「あにめ」？"),
        (
            "ime-jifi-rudo]wosentakusuru.",
            "いめーじふぃーるど」をせんたくする。",
        ),
    ] {
        assert!(spans_of(raw).is_empty(), "{raw}");
        assert_eq!(romaji_to_hiragana(raw), expected, "{raw}");
    }
    for path in [
        "https://example.org/ongakuz/eiga",
        "./ongakuz/eiga",
        "ongakuz/eiga.txt",
        "ongakuz/eiga/data",
        "https://example.org/z/z/eiga",
    ] {
        assert_eq!(romaji_to_hiragana(path), path);
    }
}

#[test]
fn broad_products_and_common_english_survive_all_four_contexts() {
    let words = [
        "google",
        "github",
        "youtube",
        "discord",
        "twitter",
        "instagram",
        "facebook",
        "reddit",
        "tiktok",
        "amazon",
        "netflix",
        "spotify",
        "steam",
        "slack",
        "zoom",
        "notion",
        "gmail",
        "teams",
        "line",
        "microsoft",
        "windows",
        "macos",
        "apple",
        "android",
        "iphone",
        "chrome",
        "firefox",
        "safari",
        "vscode",
        "chatgpt",
        "openai",
        "gemini",
        "claude",
        "codex",
        "python",
        "rust",
        "docker",
        "linux",
        "ubuntu",
        "javascript",
        "typescript",
        "react",
        "nodejs",
        "java",
        "server",
        "test",
        "hello",
        "world",
        "coffee",
        "music",
        "game",
        "update",
        "search",
        "mail",
        "video",
        "link",
        "pdf",
        "usb",
        "api",
        "cpu",
        "gpu",
        "sns",
        "wifi",
        "html",
        "css",
        "sql",
        "json",
        "url",
        "pc",
        "YouTube",
        "Discord",
        "ChatGPT",
        "GitHub",
        "Google",
        "VSCode",
        "iPhone",
        "iphone15",
        "python3",
        "mp4",
        "linkedin",
        "nvidia",
        "vim",
        "web",
        "office",
        "camera",
        "mouse",
        "playstation",
        "account",
        "evernote",
        "headphones",
        "intel",
        "railway",
        "router",
        "unity",
        "watch",
        "whatsapp",
        "workspace",
    ];
    let contexts = [
        ("", "dekensaku", "", "でけんさく"),
        ("saikinha", "dekensaku", "さいきんは", "でけんさく"),
        ("saikin", "wotsukau", "さいきん", "をつかう"),
        ("kyouha", "", "きょうは", ""),
    ];
    let lexicon = MemoryLexicon::new();
    for (prefix, suffix, kana_prefix, kana_suffix) in contexts {
        for word in words {
            let raw = format!("{prefix}{word}{suffix}");
            let expected = format!("{kana_prefix}{word}{kana_suffix}");
            assert_eq!(spans_of(&raw), [word], "{raw}");
            let mut live = LiveSession::new();
            type_ascii(&mut live, &lexicon, &raw);
            let converted = live.convert(&lexicon);
            assert_eq!(converted.reading, expected, "{raw}");
            assert!(
                converted.display_text.contains(word),
                "{raw}: {:?}",
                converted.display_text
            );
            assert_eq!(live.commit().text, expected, "{raw}");
        }
    }
}

#[test]
fn unlisted_unambiguous_english_generalizes_across_contexts_and_casing() {
    let unlisted = [
        "obsidian",
        "Obsidian",
        "minecraft",
        "Minecraft",
        "postgres",
        "Postgres",
        "kubernetes",
        "Kubernetes",
        "photoshop",
        "Photoshop",
        "bluetooth",
        "Bluetooth",
        "download",
        "Download",
        "keyboard",
        "Keyboard",
        "password",
        "Password",
        "markdown",
        "Markdown",
        "backend",
        "frontend",
    ];
    let contexts = [
        ("", "dekensaku", "", "でけんさく"),
        ("saikinha", "dekensaku", "さいきんは", "でけんさく"),
        ("saikin", "wotsukau", "さいきん", "をつかう"),
        ("kyouha", "", "きょうは", ""),
    ];
    let lexicon = MemoryLexicon::new();
    for (prefix, suffix, kana_prefix, kana_suffix) in contexts {
        for word in unlisted {
            let raw = format!("{prefix}{word}{suffix}");
            let expected = format!("{kana_prefix}{word}{kana_suffix}");
            assert_eq!(spans_of(&raw), [word], "{raw}");
            let mut live = LiveSession::new();
            type_ascii(&mut live, &lexicon, &raw);
            assert_eq!(live.convert(&lexicon).reading, expected, "{raw}");
            assert_eq!(live.commit().text, expected, "{raw}");
        }
    }

    // Unlisted 3-letter vowelless acronyms and unlisted vowel-ending words.
    for (raw, span, expected) in [
        ("rtxdekensaku", "rtx", "rtxでけんさく"),
        ("saikinhartxdekensaku", "rtx", "さいきんはrtxでけんさく"),
        ("saikinrtxwotsukau", "rtx", "さいきんrtxをつかう"),
        ("kyouhartx", "rtx", "きょうはrtx"),
        ("sdkdekensaku", "sdk", "sdkでけんさく"),
        ("saikinhasdkdekensaku", "sdk", "さいきんはsdkでけんさく"),
        ("saikinsdkwotsukau", "sdk", "さいきんsdkをつかう"),
        ("kyouhasdk", "sdk", "きょうはsdk"),
        ("upgradedekensaku", "upgrade", "upgradeでけんさく"),
        ("onlinedekensaku", "online", "onlineでけんさく"),
        ("offlinedekensaku", "offline", "offlineでけんさく"),
        ("excludedekensaku", "exclude", "excludeでけんさく"),
        ("commanddekensaku", "command", "commandでけんさく"),
        (
            "saikinhacommanddekensaku",
            "command",
            "さいきんはcommandでけんさく",
        ),
        (
            "saikincommandwotsukau",
            "command",
            "さいきんcommandをつかう",
        ),
        ("korehakyouhaobsidian", "obsidian", "これはきょうはobsidian"),
        (
            "korehakyouhaslackdekensaku",
            "slack",
            "これはきょうはslackでけんさく",
        ),
        ("koredehaobsidian", "obsidian", "これではobsidian"),
        ("moderndekensaku", "modern", "modernでけんさく"),
        ("desktopdekensaku", "desktop", "desktopでけんさく"),
        ("hardwaredekensaku", "hardware", "hardwareでけんさく"),
        ("softwaredekensaku", "software", "softwareでけんさく"),
        ("workflowdekensaku", "workflow", "workflowでけんさく"),
        (
            "saikinhamoderndekensaku",
            "modern",
            "さいきんはmodernでけんさく",
        ),
        (
            "saikinhadesktopdekensaku",
            "desktop",
            "さいきんはdesktopでけんさく",
        ),
        (
            "saikinhahardwaredekensaku",
            "hardware",
            "さいきんはhardwareでけんさく",
        ),
        (
            "saikinhaworkflowdekensaku",
            "workflow",
            "さいきんはworkflowでけんさく",
        ),
        ("automaticdekensaku", "automatic", "automaticでけんさく"),
        ("kyouhadestroy", "destroy", "きょうはdestroy"),
        ("kyouhainternet", "internet", "きょうはinternet"),
        ("kyouhaterminal", "terminal", "きょうはterminal"),
        ("kyouhaprovider", "provider", "きょうはprovider"),
        ("internetdekensaku", "internet", "internetでけんさく"),
        ("terminalwotsukau", "terminal", "terminalをつかう"),
        ("containerdekensaku", "container", "containerでけんさく"),
        (
            "saikincontainerwotsukau",
            "container",
            "さいきんcontainerをつかう",
        ),
        ("generatordekensaku", "generator", "generatorでけんさく"),
        (
            "saikingeneratorwotsukau",
            "generator",
            "さいきんgeneratorをつかう",
        ),
        ("discordde", "discord", "discordで"),
        ("Discordde", "Discord", "Discordで"),
        ("androidde", "android", "androidで"),
        ("worldde", "world", "worldで"),
        ("pythonno", "python", "pythonの"),
        ("amazonno", "amazon", "amazonの"),
        ("windowsha", "windows", "windowsは"),
        ("slackkara", "slack", "slackから"),
        ("rustto", "rust", "rustと"),
    ] {
        assert_eq!(spans_of(raw), [span], "{raw}");
        assert_mixed_typing(raw, expected, None);
    }
}

#[test]
fn ambiguous_ai_and_native_japanese_stay_kana_while_uppercase_ai_stays_ascii() {
    let lexicon = MemoryLexicon::new();
    for (raw, expected) in [
        ("ai", "あい"),
        ("aidekensaku", "あいでけんさく"),
        ("saikinhaaidekensaku", "さいきんはあいでけんさく"),
        ("saikinaiwotsukau", "さいきないをつかう"),
        ("kyouhaai", "きょうはあい"),
        ("togame", "とがめ"),
        ("togameru", "とがめる"),
        ("hagemini", "はげみに"),
        ("hageminisuru", "はげみにする"),
        ("hagemininaru", "はげみになる"),
        ("gamen", "がめん"),
        ("gametsui", "がめつい"),
        ("nagameru", "ながめる"),
        ("kagame", "かがめ"),
        ("chottodesu", "ちょっとです"),
        ("shuttou", "しゅっとう"),
        ("shissuru", "しっする"),
        ("shittodesu", "しっとです"),
        ("kesshite", "けっして"),
        ("kesshita", "けっした"),
        ("zasshi", "ざっし"),
        ("isshoni", "いっしょに"),
        ("shuppatsusuru", "しゅっぱつする"),
        ("setsumeisuru", "せつめいする"),
        ("kaiketsusuru", "かいけつする"),
        ("shitsumon", "しつもん"),
        ("hitsuyou", "ひつよう"),
        ("nihonoshirase", "にほのしらせ"),
        ("saikinoshiete", "さいきのしえて"),
        ("saikinokashi", "さいきのかし"),
        ("kyouhamondai", "きょうはもんだい"),
        ("saikinyoubi", "さいきにょうび"),
        ("saikinanata", "さいきななた"),
        ("jikanai", "じかない"),
        ("vaiorinwo", "ゔぁいおりんを"),
        ("evangerionwo", "えゔぁんげりおんを"),
        ("faitowo", "ふぁいとを"),
        ("Kyouha", "きょうは"),
        ("Anatade", "あなたで"),
    ] {
        assert!(spans_of(raw).is_empty(), "{raw}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, raw);
        assert_eq!(live.convert(&lexicon).reading, expected, "{raw}");
        assert_eq!(live.commit().text, expected, "{raw}");
    }

    // Uppercase AI stays ASCII in every context.
    for (raw, expected) in [
        ("AI", "AI"),
        ("AIdekensaku", "AIでけんさく"),
        ("saikinhaAIdekensaku", "さいきんはAIでけんさく"),
        ("saikinAIwotsukau", "さいきんAIをつかう"),
        ("kyouhaAI", "きょうはAI"),
    ] {
        assert_eq!(spans_of(raw), ["AI"], "{raw}");
        assert_mixed_typing(raw, expected, None);
    }

    // Live typing a Japanese verb never flashes English on a pending consonant.
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "kyouhatabemashita");
    assert_eq!(
        steps["kyouhatabemashit".len() - 1].reading,
        "きょうはたべまし"
    );
    assert_eq!(steps["kyouhatabemashit".len() - 1].pending_romaji, "t");
    assert_eq!(steps.last().expect("typed").reading, "きょうはたべました");

    // Standalone unlisted lowercase English stems without Japanese followers stay unsplit.
    for word in [
        "opening",
        "pointing",
        "painting",
        "meaning",
        "happening",
        "reasoning",
        "exclude",
        "offline",
        "upgrade",
    ] {
        assert!(spans_of(word).is_empty(), "{word}");
    }

    // Options still control auto_english_mix and www_literal cleanly.
    let no_mix = RomajiOptions {
        auto_english_mix: false,
        ..RomajiOptions::default()
    };
    assert_eq!(
        romaji_to_hiragana_with_options("Discorddekensaku", no_mix),
        "ぢsこrっでけんさく"
    );
    assert_eq!(
        romaji_to_hiragana_with_options("YouTubedekensaku", no_mix),
        "ようつべでけんさく"
    );
    assert!(spans_of("kyouhawww").is_empty());
    assert!(spans_of("wwwdekensaku").is_empty());
}

#[test]
fn bounded_scanning_handles_long_mixed_and_japanese_inputs() {
    let repeated_particles = format!("saikin{}discorddekensaku", "ha".repeat(20));
    assert_eq!(spans_of(&repeated_particles), ["discord"]);

    let repeated_unlisted = format!("saikin{}obsidiandekensaku", "ha".repeat(20));
    assert_eq!(spans_of(&repeated_unlisted), ["obsidian"]);

    let long_unlisted = format!("kyouha{}", "bcdfg".repeat(12));
    assert!(spans_of(&long_unlisted).is_empty());

    let long_japanese = "kyouhaiitenkidesunotokorode".repeat(6);
    assert!(spans_of(&long_japanese).is_empty());
}

#[test]
fn slash_nakaguro_stays_japanese_while_typing_without_breaking_paths() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "jon/sumisu");
    assert_eq!(steps["jon/".len() - 1].reading, "じょん・");
    assert_eq!(steps["jon/s".len() - 1].reading, "じょん・");
    assert_eq!(steps["jon/s".len() - 1].pending_romaji, "s");
    assert_eq!(steps["jon/su".len() - 1].reading, "じょん・す");
    assert_eq!(steps.last().expect("typed").reading, "じょん・すみす");

    for path in ["https://", "src/", "api/", "Rust/"] {
        assert_eq!(romaji_to_hiragana(path), path, "{path}");
    }
}

#[test]
fn slash_nakaguro_does_not_flicker_on_trailing_partial_romaji() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "nani/doko");
    assert_eq!(steps["nani/do".len() - 1].reading, "なに・ど");
    assert_eq!(steps["nani/dok".len() - 1].reading, "なに・ど");
    assert_eq!(steps["nani/dok".len() - 1].pending_romaji, "k");
    assert_eq!(steps["nani/doko".len() - 1].reading, "なに・どこ");

    let mut live = LiveSession::new();
    let steps = type_ascii_steps(&mut live, &lexicon, "kyou/ashita");
    assert_eq!(steps["kyou/ashi".len() - 1].reading, "きょう・あし");
    assert_eq!(steps["kyou/ashit".len() - 1].reading, "きょう・あし");
    assert_eq!(steps["kyou/ashit".len() - 1].pending_romaji, "t");
    assert_eq!(steps["kyou/ashita".len() - 1].reading, "きょう・あした");
}

#[test]
fn one_shot_romaji_matches_live_for_pure_lowercase_english() {
    let lexicon = MemoryLexicon::new();
    for (typed, expected) in [
        ("apino", "apiの"),
        ("gitwo", "gitを"),
        ("rustde", "rustで"),
        ("0xff", "0xff"),
    ] {
        assert_eq!(romaji_to_hiragana(typed), expected, "{typed}");
        let mut live = LiveSession::new();
        type_ascii(&mut live, &lexicon, typed);
        assert_eq!(live.view().reading, expected, "{typed}");
    }
}
