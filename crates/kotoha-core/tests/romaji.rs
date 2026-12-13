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
