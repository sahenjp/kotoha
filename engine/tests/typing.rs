//! Key-level tests against the real dictionary, without the language model.
//!
//! Build it first: `cargo run --release -- build data target/kotoha.dict`.

use kotoha::{
    dict::Dict,
    learn::Memory,
    session::{Config, Engine, Key, Mods, Session, Style, View},
    worker::Worker,
};

struct Desk {
    e: Engine,
    s: Session,
    /// Application text, as commits and deletions would leave it.
    text: String,
    passed: Vec<Key>,
}

impl Desk {
    fn new() -> Self {
        let path = std::env::var("KOTOHA_DICT").unwrap_or("../target/kotoha.dict".into());
        let dict = Dict::open(path.as_ref()).expect("build target/kotoha.dict before testing");
        let config = Config { neural: false, ..Config::default() };
        let e = Engine { dict, memory: Memory::default(), worker: Worker::new(vec![]), config };
        Self { e, s: Session::default(), text: String::new(), passed: vec![] }
    }

    /// Types literal characters and `<names>`; `S-` and `C-` add modifiers.
    fn keys(&mut self, script: &str) -> &mut Self {
        let mut rest = script;
        while let Some(c) = rest.chars().next() {
            let (key, mods);
            if let Some((name, tail)) = rest.strip_prefix('<').and_then(|r| r.split_once('>')) {
                rest = tail;
                mods = Mods { shift: name.contains("S-"), ctrl: name.contains("C-"), other: false };
                key = match name.trim_start_matches("C-").trim_start_matches("S-") {
                    "sp" => Key::Space,
                    "cr" => Key::Enter,
                    "esc" => Key::Escape,
                    "bs" => Key::Backspace,
                    "del" => Key::Delete,
                    "l" => Key::Left,
                    "r" => Key::Right,
                    "up" => Key::Up,
                    "dn" => Key::Down,
                    "tab" => Key::Tab,
                    "home" => Key::Home,
                    n if n.starts_with('F') => Key::F(n[1..].parse().unwrap()),
                    n => Key::Char(n.chars().next().unwrap()),
                };
            } else {
                rest = &rest[c.len_utf8()..];
                (key, mods) = (Key::Char(c), Mods::default());
            }
            if !self.s.active() {
                self.s.set_context(&self.text);
            }
            if !self.s.key(&mut self.e, key, mods) {
                self.passed.push(key);
            }
            let v = self.view();
            for _ in 0..v.delete {
                self.text.pop();
            }
            self.text.push_str(&v.commit);
        }
        self
    }

    fn view(&mut self) -> View {
        self.s.view(&self.e)
    }

    /// Text on screen once typing has paused.
    fn shown(&mut self) -> String {
        self.s.tick(&mut self.e);
        self.now()
    }

    fn now(&mut self) -> String {
        self.view().spans.iter().map(|s| s.0.as_str()).collect()
    }

    fn focus(&mut self) -> String {
        self.view().spans.iter().filter(|s| s.1 == Style::Focus).map(|s| s.0.as_str()).collect()
    }
}

fn commit(keys: &str) -> String {
    Desk::new().keys(keys).keys("<cr>").text.clone()
}

#[test]
fn live_conversion_commits_what_is_shown() {
    let mut d = Desk::new();
    d.keys("kyouhaiitenkidesune");
    let shown = d.shown();
    assert_eq!(shown, "今日はいい天気ですね");
    assert_eq!(d.keys("<cr>").text, shown);
    assert!(!d.s.active());
    assert!(d.view().spans.is_empty());
}

#[test]
fn text_on_screen_never_churns_while_typing() {
    for keys in ["kyouhaiitenkidesune", "ashitahagakkouniikukaramatanetteittanoni", "nihongonyuuryokuwotukurinaosu"] {
        let mut d = Desk::new();
        let mut settled = String::new();
        for c in keys.chars() {
            d.keys(&c.to_string());
            let now = d.now();
            assert!(now.starts_with(&settled), "{settled} became {now}");
            assert!(!now.contains(|c: char| c.is_ascii_digit()), "digits nobody typed: {now}");
            // Everything after the settled part must be plain kana or keys.
            let kanji = now.char_indices().filter(|(_, c)| kotoha::kana::is_kanji(*c)).last();
            settled = kanji.map_or(String::new(), |(i, c)| now[..i + c.len_utf8()].to_owned());
        }
        assert!(!settled.is_empty(), "closed phrases should convert during typing");
    }
}

#[test]
fn a_pause_converts_and_typing_on_keeps_it() {
    let mut d = Desk::new();
    d.keys("kyou");
    assert_eq!(d.now(), "きょう");
    assert_eq!(d.shown(), "今日");
    d.keys("ha");
    assert_eq!(d.now(), "今日は");
    d.keys("<bs><bs>");
    assert_eq!(d.now(), "きょ");
}

#[test]
fn the_first_suggestion_is_what_enter_commits() {
    for keys in ["kyouhaiitenki", "asitahagakkouniikimasu", "nihongowonyuuryokusuru", "hashi"] {
        let mut d = Desk::new();
        for c in keys.chars() {
            d.keys(&c.to_string());
        }
        let first = d.view().cands[0].0.clone();
        d.keys("<cr>");
        assert!(d.text.ends_with(&first), "{keys}: {first} but {}", d.text);
    }
}

#[test]
fn taking_a_suggestion_keeps_every_key() {
    for (keys, end) in [("sanpon", 'ん'), ("sanponiiko", 'こ'), ("kishak", 'k')] {
        let mut d = Desk::new();
        d.keys(keys).keys("<tab><esc><cr>");
        assert!(d.text.ends_with(end) || !d.text.contains("散歩"), "{keys}: {}", d.text);
        let mut d = Desk::new();
        d.keys(keys).keys("<tab>");
        let shown = d.now();
        d.keys("<cr>");
        assert_eq!(d.text, shown, "{keys}");
    }
}

/// A model that never answers must not freeze the list on old text. A shell
/// stands in for the model, hence Unix only.
#[cfg(unix)]
#[test]
fn a_silent_model_does_not_freeze_the_list() {
    let mut d = Desk::new();
    let script = "printf 'ready\\n'; while read -r l; do :; done";
    d.e.worker = Worker::new(vec!["/bin/sh".into(), "-c".into(), script.into()]);
    d.e.config.neural = true;
    d.e.worker.start();
    while !d.e.worker.ready() {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    d.keys("sanponiiko");
    d.keys("<tab><cr>");
    assert!(d.text.starts_with("散歩に") && d.text.chars().count() > 3, "{}", d.text);
    let mut seen = vec![];
    for c in "sanponiikou".chars() {
        d.keys(&c.to_string());
        seen.push(d.view().cands.first().map(|c| c.0.clone()));
    }
    assert_ne!(seen[4], seen[10], "{seen:?}");
}

#[test]
fn digits_still_type_beside_suggestions() {
    let mut d = Desk::new();
    d.keys("kisha");
    assert!(d.view().cands.len() > 1);
    d.keys("2");
    assert_eq!(d.text, "");
    d.keys("<bs><tab><esc><cr>");
    assert!(!d.text.is_empty());
}

#[test]
fn slow_typing_is_steady_too() {
    let mut d = Desk::new();
    let mut seen = vec![];
    for c in "kyouhaiitenkidesune".chars() {
        d.keys(&c.to_string());
        seen.push(d.shown());
    }
    assert!(!seen.iter().any(|s| s.contains('向')), "{seen:?}");
    assert_eq!(d.shown(), "今日はいい天気ですね");
    let mut d = Desk::new();
    d.keys("hasi");
    d.shown();
    d.keys("ru");
    assert_eq!(d.shown(), "走る");
}

#[test]
fn romaji_is_never_guessed_to_be_english() {
    // These were mangled into Latin fragments by the previous engine.
    assert_eq!(commit("madatukatteinai"), "まだ使っていない");
    assert_eq!(commit("de-tasettoiru"), "データセットいる");
    assert_eq!(commit("made"), "まで");
    for word in ["are", "to", "no", "on", "same"] {
        let t = commit(word);
        assert!(!t.is_ascii(), "{word} became {t}");
    }
}

#[test]
fn unfinished_keys_stay_visible() {
    let mut d = Desk::new();
    d.keys("hon");
    assert_eq!(d.shown(), "ほn");
    d.keys("<cr>");
    assert_eq!(d.text, "本");
}

#[test]
fn english_words() {
    assert_eq!(commit("github"), "GitHub");
    assert_eq!(commit("kyouhaAPIwotsukau"), "今日はAPIを使う");
    assert_eq!(commit("Rustdekaku"), "Rustで書く");
    assert_eq!(commit("Hello"), "Hello");
}

#[test]
fn numbers_keep_their_punctuation() {
    assert_eq!(commit("3.14"), "3.14");
    assert_eq!(commit("1,000"), "1,000");
    assert_eq!(commit("10:30"), "10:30");
}

#[test]
fn backspace_edits_kana_then_leaves() {
    let mut d = Desk::new();
    d.keys("kya<bs>");
    assert_eq!(d.shown(), "き");
    d.keys("<bs>");
    assert!(!d.s.active());
    d.keys("<bs>");
    assert_eq!(d.passed, [Key::Backspace]);
}

#[test]
fn caret_editing_inserts_in_the_middle() {
    let mut d = Desk::new();
    d.keys("aue<l><l>");
    assert_eq!((d.shown().as_str(), d.view().caret), ("あうえ", 1));
    d.keys("i");
    assert_eq!((d.shown().as_str(), d.view().caret), ("あいうえ", 2));
    d.keys("<bs>");
    assert_eq!(d.shown(), "あうえ");
}

#[test]
fn space_opens_candidates_without_changing_text() {
    let mut d = Desk::new();
    d.keys("kisha");
    let before = d.shown();
    d.keys("<sp>");
    let v = d.view();
    assert_eq!(d.focus(), before);
    assert_eq!(v.pick, Some(0));
    assert!(v.cands.len() > 3 && v.cands.len() <= 9, "{:?}", v.cands);
    let second = v.cands[1].0.clone();
    d.keys("<sp><cr>");
    assert_eq!(d.text, second);
}

#[test]
fn shift_space_and_escape_walk_back() {
    let mut d = Desk::new();
    d.keys("kisha<sp><sp><sp><S-sp>");
    assert_eq!(d.view().pick, Some(1));
    d.keys("<esc>");
    assert!(d.view().pick.is_none() && d.s.active());
    d.keys("<esc>");
    assert!(!d.s.active());
    assert_eq!(d.text, "");
}

#[test]
fn digits_pick_a_candidate() {
    let mut d = Desk::new();
    d.keys("kisha<sp>");
    let third = d.view().cands[2].0.clone();
    d.keys("3");
    assert_eq!(d.text, third);
}

#[test]
fn digits_type_when_no_window_is_open() {
    assert_eq!(commit("dai3kai"), "第3回");
}

#[test]
fn phrases_can_be_resized() {
    let mut d = Desk::new();
    d.keys("kyouhaisha<sp>");
    let whole = d.shown();
    let was = d.focus();
    d.keys("<S-l>");
    assert_ne!(d.focus(), was, "from {whole}");
    let n = d.view().spans.len();
    assert!(n >= 2);
    d.keys("<r>");
    assert_ne!(d.view().spans[0].1, Style::Focus);
    d.keys("<cr>");
    assert!(!d.text.is_empty());
}

#[test]
fn function_keys_change_script() {
    assert_eq!(commit("tesuto<F6>"), "てすと");
    assert_eq!(commit("nihongo<F7>"), "ニホンゴ");
    assert_eq!(commit("tesuto<F8>"), "ﾃｽﾄ");
    assert_eq!(commit("abc<F9>"), "ａｂｃ");
    assert_eq!(commit("abc<F10>"), "abc");
    assert_eq!(commit("abc<F10><F10>"), "ABC");
    assert_eq!(commit("abc<F10><F10><F10>"), "Abc");
}

#[test]
fn typing_over_a_selection_commits_it() {
    let mut d = Desk::new();
    d.keys("ame<sp>");
    let chosen = d.shown();
    d.keys("ga");
    assert_eq!(d.text, chosen);
    assert_eq!(d.shown(), "が");
}

#[test]
fn a_correction_is_remembered_once() {
    let mut d = Desk::new();
    d.keys("kisha<sp>");
    let want = d.view().cands[2].0.clone();
    d.keys("3");
    d.text.clear();
    d.s.forget_context();
    d.keys("kisha<cr>");
    assert_eq!(d.text, want);
    d.text.clear();
    d.keys("kisha<sp><C-del><esc><esc>");
    d.keys("kisha<cr>");
    assert_ne!(d.text, want);
}

#[test]
fn accepting_a_conversion_teaches_nothing() {
    let mut d = Desk::new();
    d.keys("kyouhahare<cr>");
    assert!(d.e.memory.hints("きょうははれ", "").is_empty());
}

#[test]
fn private_fields_leave_no_trace() {
    let mut d = Desk::new();
    d.s.private = true;
    d.keys("kisha<sp>3kisha<sp>3");
    assert!(d.e.memory.hints("きしゃ", "").is_empty());
    assert!(d.e.memory.predict("きし", 1).is_empty());
}

#[test]
fn undo_restores_the_composition() {
    let mut d = Desk::new();
    d.keys("ohayou<cr>");
    let t = d.text.clone();
    assert!(!t.is_empty());
    d.keys("<C-bs>");
    assert_eq!(d.text, "");
    assert_eq!(d.shown(), t);
}

#[test]
fn tab_completes_a_repeated_phrase() {
    let mut d = Desk::new();
    d.keys("otsukaresamadesu<cr>otsukaresamadesu<cr>");
    d.text.clear();
    d.keys("otsuka");
    let v = d.view();
    assert_eq!(v.pick, None, "typing must not choose a row");
    assert!(v.cands[1..].iter().any(|c| c.0 == "お疲れ様です"), "{:?}", v.cands);
    d.keys("<tab>");
    assert_eq!(d.now(), "お疲れ様です");
    d.keys("<cr>");
    assert_eq!(d.text, "お疲れ様です");
}

#[test]
fn idle_keys_belong_to_the_application() {
    let mut d = Desk::new();
    d.keys("<cr><sp><esc><tab><C-c><l>");
    assert_eq!(d.passed.len(), 6);
    assert_eq!(d.text, "");
}

#[test]
fn shortcuts_do_not_leak_while_composing() {
    let mut d = Desk::new();
    d.keys("ai<C-c>");
    assert!(d.passed.is_empty() && d.s.active());
}

#[test]
fn a_redraw_never_repeats_an_edit() {
    let mut d = Desk::new();
    d.keys("ohayou<cr>");
    d.s.set_context("おはよう");
    assert!(d.s.key(&mut d.e, Key::Backspace, Mods { ctrl: true, ..Mods::default() }));
    assert_eq!(d.view().delete, 4);
    assert_eq!(d.view().delete, 0);
    d.s.key(&mut d.e, Key::Enter, Mods::default());
    assert_eq!(d.view().commit, "おはよう");
    assert_eq!(d.view().commit, "");
}

#[test]
fn undo_needs_the_text_to_be_there() {
    let mut d = Desk::new();
    d.keys("ohayou<cr>");
    // The user clicked elsewhere.
    d.text = "別の場所".into();
    d.keys("<C-bs>");
    assert_eq!(d.text, "別の場所");
    assert_eq!(d.passed, [Key::Backspace]);
}

#[test]
fn particles_after_english_keep_the_rest() {
    let mut d = Desk::new();
    d.keys("kaku<home>Rustde");
    assert_eq!(d.shown(), "Rustでかく");
}

#[test]
fn very_long_input_survives() {
    let mut d = Desk::new();
    let keys = "vulile".repeat(170);
    d.keys(&keys);
    let n = d.shown().chars().count();
    assert!(n >= 400, "{n}");
    d.keys("<sp><S-l><cr>");
    assert!(d.text.chars().count() >= 400);
}

#[test]
fn case_cycling_respects_characters() {
    let mut d = Desk::new();
    d.keys("kya<bs>a<F10><F10><F10><F10><cr>");
    assert!(d.text.starts_with('き'));
}

#[test]
fn hidden_rows_cannot_be_picked() {
    let mut d = Desk::new();
    d.e.config.page = 3;
    d.keys("kisha<sp>4");
    assert_eq!(d.text, "");
    assert_eq!(d.view().cands.len(), 3);
}

#[test]
fn random_keys_never_panic() {
    let mut d = Desk::new();
    let names = "a i u k s t n y h A G 1 9 . , - / <sp> <S-sp> <cr> <esc> <bs> <C-bs> <del> <l> <r> <S-l> <S-r> \
                 <up> <dn> <tab> <home> <F6> <F7> <F8> <F9> <F10> <C-del> <C-h> <C-n>";
    let names: Vec<&str> = names.split_whitespace().collect();
    let mut x = 11u64;
    for _ in 0..6000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        d.keys(names[(x >> 33) as usize % names.len()]);
        let v = d.view();
        let n: usize = v.spans.iter().map(|s| s.0.chars().count()).sum();
        assert!(v.caret <= n);
        assert!(v.pick.is_none_or(|p| p < v.cands.len()));
    }
}
