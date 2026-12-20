use kotoha_core::{
    ConvertOptions, DynamicEntry, EntryRef, HistoryBoosts, Lattice, LatticePath, Lexicon,
    LiveSession, MemoryLexicon, SessionMode, SessionOptions, SessionView, align_surface_segments,
    segment_candidates, segment_path,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Word {
    start: usize,
    end: usize,
    surface: &'static str,
    lid: u16,
    rid: u16,
    cost: i64,
}

#[test]
fn viterbi_and_backward_astar_match_exhaustive_paths() {
    let reading = "あいう";
    let entries = [
        (0, 3, "一", 1, 2),
        (0, 3, "一", 3, 4),
        (0, 3, "一二", 2, 1),
        (0, 6, "一二", 4, 3),
        (0, 6, "", 1, 1),
        (0, 9, "一二三", 2, 3),
        (3, 6, "二", 2, 4),
        (3, 6, "弐", 4, 2),
        (3, 9, "二三", 1, 2),
        (6, 9, "三", 2, 3),
        (6, 9, "参", 3, 1),
    ];
    for seed in 0..16 {
        let mut lexicon = MemoryLexicon::new();
        let cost = |value| (value * 13 + seed * 7) % 31 - 15;
        let mut words = Vec::new();
        for (i, (start, end, surface, lid, rid)) in entries.into_iter().enumerate() {
            let word_cost = cost(i as i32 * (seed + 1));
            lexicon.insert(&reading[start..end], surface, lid, rid, word_cost as i16);
            words.push(Word {
                start,
                end,
                surface,
                lid,
                rid,
                cost: i64::from(word_cost),
            });
        }
        for id in 0..=4 {
            lexicon.set_boundary_prefix_cost(id, cost(i32::from(id) * 5));
            lexicon.set_boundary_suffix_cost(id, cost(i32::from(id) * 7));
            for other in 0..=4 {
                lexicon.set_connection_cost(id, other, cost(i32::from(id * 5 + other)));
            }
        }
        let boosts = HashMap::from([
            (("あ".to_owned(), "一".to_owned()), -i32::MAX),
            (("う".to_owned(), "参".to_owned()), i32::MAX),
        ]);

        for cuts in [&[][..], &[3][..], &[6, 3, 6][..]] {
            let mut graph = words.clone();
            for start in (0..reading.len()).step_by(3) {
                let end_of_run = cuts
                    .iter()
                    .copied()
                    .filter(|&cut| cut > start)
                    .min()
                    .unwrap_or(reading.len());
                for end in [start + 3, end_of_run] {
                    graph.push(Word {
                        start,
                        end,
                        surface: &reading[start..end],
                        lid: 0,
                        rid: 0,
                        cost: 40_000 + 10_000 * reading[start..end].chars().count() as i64,
                    });
                }
            }
            graph.retain(|word| !cuts.iter().any(|&cut| word.start < cut && cut < word.end));
            let mut oracle = Oracle {
                graph: &graph,
                lexicon: &lexicon,
                reading,
                boosts: &boosts,
                cheapest: HashMap::new(),
            };
            oracle.walk(0, 0, 0, "");

            for prefix_constraint in [None, Some("一二"), Some("一二三四"), Some("不可能")]
            {
                let options = ConvertOptions {
                    prefix_constraint,
                    forced_boundaries: cuts,
                    history_boosts: Some(&boosts),
                    ..Default::default()
                };
                let paths = Lattice.convert_nbest(&lexicon, reading, 128, options.clone());
                assert!(
                    paths
                        .windows(2)
                        .all(|pair| pair[0].total_cost <= pair[1].total_cost)
                );
                let expected: HashMap<_, _> = oracle
                    .cheapest
                    .iter()
                    .filter(|(surface, _)| {
                        prefix_constraint.is_none_or(|prefix| {
                            surface.starts_with(prefix) || prefix.starts_with(surface.as_str())
                        })
                    })
                    .map(|(surface, &cost)| (surface.clone(), cost))
                    .collect();
                assert_eq!(paths.len(), expected.len(), "seed={seed} cuts={cuts:?}");
                assert_eq!(
                    paths
                        .iter()
                        .map(|path| (path.surface.clone(), path.total_cost))
                        .collect::<HashMap<_, _>>(),
                    expected
                );
                assert_eq!(
                    Lattice.convert_nbest(&lexicon, reading, 1, options).first(),
                    paths.first()
                );
                for path in &paths {
                    assert_path(&lexicon, reading, path, cuts);
                }
            }
        }
    }
}

struct Oracle<'a> {
    graph: &'a [Word],
    lexicon: &'a dyn Lexicon,
    reading: &'a str,
    boosts: &'a HistoryBoosts,
    cheapest: HashMap<String, i64>,
}

impl Oracle<'_> {
    fn walk(&mut self, start: usize, left: u16, cost: i64, surface: &str) {
        if start == self.reading.len() {
            let total = cost
                + i64::from(self.lexicon.connection_cost(left, 0))
                + i64::from(self.lexicon.boundary_suffix_cost(left));
            self.cheapest
                .entry(surface.to_owned())
                .and_modify(|old| *old = (*old).min(total))
                .or_insert(total);
            return;
        }
        for word in self.graph.iter().filter(|word| word.start == start) {
            let prefix = if start == 0 {
                self.lexicon.boundary_prefix_cost(word.lid)
            } else {
                0
            };
            let boost = self
                .boosts
                .get(&(
                    self.reading[start..word.end].to_owned(),
                    word.surface.to_owned(),
                ))
                .copied()
                .unwrap_or(0);
            let next_cost = cost
                + word.cost
                + i64::from(prefix)
                + i64::from(boost)
                + i64::from(self.lexicon.connection_cost(left, word.lid));
            self.walk(
                word.end,
                word.rid,
                next_cost,
                &format!("{surface}{}", word.surface),
            );
        }
    }
}

fn assert_path(lexicon: &dyn Lexicon, reading: &str, path: &LatticePath, cuts: &[usize]) {
    let mut cursor = 0;
    let mut previous = 0;
    let mut cost = 0;
    let mut surface = String::new();
    for node in &path.nodes {
        assert_eq!(node.start, cursor);
        assert!(!cuts.iter().any(|&cut| node.start < cut && cut < node.end));
        if cursor == 0 {
            cost += i64::from(lexicon.boundary_prefix_cost(node.lid));
        }
        cost += node.word_cost + i64::from(lexicon.connection_cost(previous, node.lid));
        previous = node.rid;
        cursor = node.end;
        surface.push_str(&node.surface);
    }
    cost += i64::from(lexicon.connection_cost(previous, 0))
        + i64::from(lexicon.boundary_suffix_cost(previous));
    assert_eq!(cursor, reading.len());
    assert_eq!(surface, path.surface);
    assert_eq!(cost, path.total_cost);
}

#[test]
fn draft_finds_the_best_completion_and_allows_recovery_after_rejection() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("とう", "当", 1, 1, 0);
    lexicon.insert("とう", "東", 1, 1, 1);
    lexicon.insert("とう", "東京", 1, 1, 20);
    lexicon.insert("きょう", "京", 2, 2, 1);
    lexicon.insert("きょう", "", 2, 2, 0);
    lexicon.insert("えき", "液体", 3, 3, 0);
    lexicon.insert("えき", "駅前", 3, 3, 1);
    lexicon.insert("えき", "駅", 3, 3, 2);
    let reading = "とうきょうえき";
    let draft = |prefix_constraint| {
        Lattice.convert_nbest(
            &lexicon,
            reading,
            1,
            ConvertOptions {
                prefix_constraint,
                ..Default::default()
            },
        )
    };

    let result = draft(Some("東京駅"));
    assert_eq!(result[0].surface, "東京駅前");
    assert_eq!(result[0].total_cost, 3);
    assert_eq!(
        result[0]
            .nodes
            .iter()
            .map(|node| node.surface.as_str())
            .collect::<Vec<_>>(),
        ["東", "京", "駅前"]
    );
    assert_eq!(draft(Some("東京駅前で"))[0].surface, "東京駅前");
    assert!(draft(Some("京都")).is_empty());
    assert_eq!(draft(None)[0].surface, "当液体");

    let opts = ConvertOptions {
        max_nbest: 2,
        ..Default::default()
    };
    assert_eq!(
        Lattice
            .convert_nbest(&lexicon, reading, 10, opts.clone())
            .len(),
        2
    );
    assert!(Lattice.convert_nbest(&lexicon, reading, 0, opts).is_empty());
    for invalid in [1, reading.len() + 1, usize::MAX] {
        assert!(
            Lattice
                .convert_nbest(
                    &lexicon,
                    reading,
                    1,
                    ConvertOptions {
                        forced_boundaries: &[invalid],
                        ..Default::default()
                    }
                )
                .is_empty()
        );
    }
}

struct MalformedLexicon;

impl Lexicon for MalformedLexicon {
    fn for_each_prefix_match<'a, F>(&'a self, _reading: &str, mut f: F)
    where
        F: FnMut(usize, EntryRef<'a>),
    {
        for len in [0, usize::MAX] {
            f(
                len,
                EntryRef {
                    surface: "bad",
                    lid: 0,
                    rid: 0,
                    cost: -1,
                },
            );
        }
    }

    fn connection_cost(&self, _left_rid: u16, _right_lid: u16) -> i32 {
        0
    }
    fn is_segment_boundary(&self, _left_rid: u16, _right_lid: u16) -> bool {
        false
    }
}

#[test]
fn unknown_spans_preserve_any_utf8_with_or_without_cuts() {
    let lexicon = MalformedLexicon;
    let input = "あいカナabc12 42🦀漢\0";
    let paths = Lattice.convert_nbest(&lexicon, input, 5, Default::default());
    assert_eq!(paths.len(), 1);
    assert_eq!(paths[0].surface, input);
    assert_eq!(
        paths[0]
            .nodes
            .iter()
            .map(|node| node.surface.as_str())
            .collect::<Vec<_>>(),
        ["あい", "カナ", "abc12", " ", "42", "🦀", "漢", "\0"]
    );
    assert!(paths[0].nodes.iter().all(|node| node.is_unknown));
    let paths = Lattice.convert_nbest(
        &lexicon,
        input,
        5,
        ConvertOptions {
            forced_boundaries: &[3, 15],
            ..Default::default()
        },
    );
    assert_eq!(paths[0].surface, input);
    assert_eq!(paths[0].nodes[0].surface, "あ");
    assert!(paths[0].nodes.iter().any(|node| node.start == 15));

    let empty = Lattice.convert_nbest(&lexicon, "", 5, Default::default());
    assert_eq!(empty.len(), 1);
    assert!(empty[0].nodes.is_empty() && empty[0].surface.is_empty());
}

fn session_dictionary() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface, id, cost) in [
        ("きょう", "今日", 1, 0),
        ("きょう", "京", 4, 10),
        ("きょう", "教", 5, 20),
        ("は", "は", 2, 0),
        ("あめ", "雨", 3, 0),
        ("あめ", "飴", 3, 10),
        ("あ", "亜", 3, 10),
        ("め", "目", 3, 10),
    ] {
        lexicon.insert(reading, surface, id, id, cost);
    }
    lexicon.set_segment_boundary(2, 3, true);
    lexicon.set_connection_cost(4, 2, 40);
    lexicon
}

#[test]
fn bunsetsu_candidates_use_context_and_include_deduplicated_script_variants() {
    let lexicon = session_dictionary();
    let reading = "きょうはあめ";
    let opts = ConvertOptions {
        forced_boundaries: &[9],
        ..Default::default()
    };
    let best = Lattice
        .convert_nbest(&lexicon, reading, 1, opts.clone())
        .remove(0);
    let segments = segment_path(&lexicon, reading, &best, opts.forced_boundaries);
    assert_eq!(
        segments
            .iter()
            .map(|part| part.surface.as_str())
            .collect::<Vec<_>>(),
        ["今日", "は", "雨"]
    );
    let candidates = segment_candidates(&lexicon, reading, &best, opts, |range| {
        (range == (0..9)).then(|| "kyou".into())
    });
    assert_eq!(
        candidates[0].candidates,
        ["今日", "教", "京", "きょう", "キョウ", "kyou"]
    );
    assert_eq!(candidates[1].candidates, ["は", "ハ"]);
    let rain = &candidates[2].candidates;
    assert_eq!(rain.len(), 7);
    assert_eq!(rain[..3], ["雨", "飴", "亜目"]);
    assert!(rain[3..5].contains(&"亜め".to_owned()));
    assert!(rain[3..5].contains(&"あ目".to_owned()));
    assert_eq!(rain[5..], ["あめ", "アメ"]);
}

fn natural_bunsetsu_dictionary() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface, id) in [
        ("きょうは", "今日は", 1),
        ("いい", "いい", 2),
        ("てんき", "天気", 3),
        ("ですね", "ですね", 4),
        ("あたらしい", "新しい", 1),
        ("きーぼーど", "キーボード", 5),
        ("を", "を", 2),
        ("かったので", "買ったので", 3),
    ] {
        lexicon.insert(reading, surface, id, id, 0);
    }
    lexicon.set_segment_boundary(1, 2, true);
    lexicon
}

#[test]
fn kototok_splits_content_heads_without_detaching_hiragana_tails() {
    let lexicon = natural_bunsetsu_dictionary();

    let reading = "きょうはいいてんきですね";
    let path = Lattice
        .convert_nbest(&lexicon, reading, 1, ConvertOptions::default())
        .remove(0);
    assert_eq!(
        segment_path(&lexicon, reading, &path, &[])
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect::<Vec<_>>(),
        ["今日は", "いい", "天気ですね"]
    );

    let reading = "あたらしいきーぼーどをかったので";
    let path = Lattice
        .convert_nbest(&lexicon, reading, 1, ConvertOptions::default())
        .remove(0);
    assert_eq!(
        segment_path(&lexicon, reading, &path, &[])
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect::<Vec<_>>(),
        ["新しい", "キーボードを", "買ったので"]
    );
}

#[test]
fn session_option_disables_kototok_inferred_boundaries() {
    let lexicon = natural_bunsetsu_dictionary();
    let reading = "きょうはいいてんきですね";

    let mut enabled = LiveSession::new();
    enabled.push_kana(reading, &lexicon);
    enabled.convert(&lexicon);
    let enabled_surfaces: Vec<_> = enabled
        .view()
        .segments
        .iter()
        .map(|segment| segment.surface.clone())
        .collect();
    assert_eq!(enabled_surfaces, ["今日は", "いい", "天気ですね"]);

    let mut disabled = LiveSession::with_options(SessionOptions {
        enable_kototok_segmentation: false,
        ..SessionOptions::default()
    });
    disabled.push_kana(reading, &lexicon);
    disabled.convert(&lexicon);
    let disabled_surfaces: Vec<_> = disabled
        .view()
        .segments
        .iter()
        .map(|segment| segment.surface.clone())
        .collect();
    assert_eq!(disabled_surfaces, ["今日は", "いい天気ですね"]);
}

#[test]
fn align_surface_segments_uses_exact_lattice_match_when_available() {
    let lexicon = natural_bunsetsu_dictionary();
    let reading = "あたらしいきーぼーどをかったので";
    let aligned = align_surface_segments(
        &lexicon,
        reading,
        "新しいキーボードを買ったので",
        ConvertOptions::default(),
        |_| None,
    )
    .expect("exact surface aligns");
    assert_eq!(
        aligned
            .iter()
            .map(|group| group.segment.surface.as_str())
            .collect::<Vec<_>>(),
        ["新しい", "キーボードを", "買ったので"]
    );
    assert!(aligned.iter().all(|group| group.candidates.len() > 1));
}

#[test]
fn align_surface_segments_aligns_oov_chunks_with_kana_anchors() {
    let lexicon = MemoryLexicon::new();
    let reading = "あたらしいきーぼーどをかったのだ";
    let aligned = align_surface_segments(
        &lexicon,
        reading,
        "新しいキーボードを買ったのだ",
        ConvertOptions::default(),
        |_| None,
    )
    .expect("kana anchors align OOV chunks");
    assert_eq!(
        aligned
            .iter()
            .map(|group| (
                group.segment.reading.as_str(),
                group.segment.surface.as_str()
            ))
            .collect::<Vec<_>>(),
        [
            ("あたらしい", "新しい"),
            ("きーぼーどを", "キーボードを"),
            ("かったのだ", "買ったのだ"),
        ]
    );
    assert!(
        aligned
            .iter()
            .all(|group| group.candidates[0] == group.segment.surface)
    );
}

#[test]
fn align_surface_segments_rejects_unalignable_acronyms() {
    let lexicon = MemoryLexicon::new();
    assert!(
        align_surface_segments(
            &lexicon,
            "えーあいつーる",
            "AIツール",
            ConvertOptions::default(),
            |_| None,
        )
        .is_none()
    );
    assert!(
        align_surface_segments(&lexicon, "", "AI", ConvertOptions::default(), |_| None).is_none()
    );
}

#[test]
fn resizing_clips_to_character_boundaries_and_keeps_neighbor_choices() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::new();
    let view = live.push_kana("きょうはあめ", &lexicon);
    assert_eq!(readings(&view), ["きょうは", "あめ"]);
    let view = live.resize_segment(-1, &lexicon);
    assert_eq!(view.mode, SessionMode::Selecting);
    assert_eq!(view.focused_segment, 0);
    assert_eq!(readings(&view), ["きょう", "はあめ"]);
    let view = live.resize_segment(2, &lexicon);
    assert_eq!(readings(&view), ["きょうはあ", "め"]);
    assert_eq!(view.segments[0].end, 15);
    assert_eq!(live.next_segment().focused_segment, 1);
    assert_eq!(
        live.resize_segment(isize::MIN, &lexicon).segments[1].reading,
        "め"
    );
    live.prev_segment();
    assert_eq!(
        readings(&live.resize_segment(isize::MAX, &lexicon)),
        ["きょうはあめ"]
    );
    assert_eq!(
        readings(&live.resize_segment(-3, &lexicon)),
        ["きょう", "はあめ"]
    );
    let chosen = live.next_candidate().segments[0].surface.clone();
    live.next_segment();
    let view = live.resize_segment(-2, &lexicon);
    assert_eq!(readings(&view), ["きょう", "は", "あめ"]);
    assert_eq!(view.segments[0].surface, chosen);
    assert_eq!(view.focused_segment, 1);
}

fn readings(view: &SessionView) -> Vec<&str> {
    view.segments
        .iter()
        .map(|segment| segment.reading.as_str())
        .collect()
}

#[test]
fn live_session_revises_guards_neural_results_and_learns_explicit_selection() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::new();
    assert_eq!(live.view().mode, SessionMode::Direct);
    let pending = live.push_ascii('k', &lexicon);
    assert_eq!(pending.mode, SessionMode::LiveComposing);
    assert_eq!(pending.pending_romaji, "k");
    assert_eq!(pending.display_text, "k");
    for ch in "you".chars() {
        live.push_ascii(ch, &lexicon);
    }
    let converted = live.view();
    assert_eq!(converted.reading, "きょう");
    assert_eq!(converted.raw_ascii, "kyou");
    assert_eq!(converted.display_text, "きょう");
    assert!(!live.apply_neural_result(pending.revision, "古い".into()));
    assert!(live.apply_neural_result(converted.revision, "今日の提案".into()));

    let selecting = live.convert(&lexicon);
    assert_eq!(selecting.mode, SessionMode::Selecting);
    assert_eq!(selecting.display_text, "今日の提案");
    assert_eq!(selecting.segments.len(), converted.segments.len());
    assert_eq!(
        selecting
            .segments
            .iter()
            .map(|segment| segment.reading.as_str())
            .collect::<Vec<_>>(),
        converted
            .segments
            .iter()
            .map(|segment| segment.reading.as_str())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        selecting.candidates,
        ["今日", "京", "教", "きょう", "キョウ", "kyou"]
    );
    let selected = live.next_candidate();
    assert_eq!(selected.display_text, "京");
    assert!(!live.apply_neural_result(selecting.revision, "古い".into()));

    let erased = live.backspace(&lexicon);
    assert_eq!(erased.mode, SessionMode::LiveComposing);
    assert_eq!(erased.reading, "きょ");
    assert_eq!(erased.raw_ascii, "kyo");
    live.push_ascii('u', &lexicon);
    live.convert(&lexicon);
    assert_eq!(live.prev_candidate().display_text, "kyou");
    assert_eq!(live.next_candidate().display_text, "今日");
    assert_eq!(live.next_candidate().display_text, "京");

    let result = live.commit();
    assert_eq!(result.text, "京");
    assert_eq!(result.reading, "きょう");
    assert!(result.was_corrected);
    assert_eq!(live.view().mode, SessionMode::Direct);
    assert!(!live.apply_neural_result(live.view().revision, "遅い".into()));
    assert_eq!(serde_json::to_value(live.view()).unwrap()["mode"], "Direct");
}

fn type_ascii_runs(live: &mut LiveSession, lexicon: &dyn Lexicon, text: &str) {
    for ch in text.chars() {
        live.push_ascii(ch, lexicon);
    }
}

#[test]
fn backspace_deletes_one_committed_hiragana_unit() {
    let lexicon = session_dictionary();

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "ka");
    assert_eq!(live.view().reading, "か");
    let erased = live.backspace(&lexicon);
    assert_eq!(erased.reading, "");
    assert_eq!(erased.mode, SessionMode::Direct);

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kyou");
    assert_eq!(live.view().reading, "きょう");
    for expected in ["きょ", "き", ""] {
        let view = live.backspace(&lexicon);
        assert_eq!(view.reading, expected);
    }
    assert_eq!(live.view().mode, SessionMode::Direct);

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kka");
    assert_eq!(live.view().reading, "っか");
    assert_eq!(live.backspace(&lexicon).reading, "っ");
    assert_eq!(live.backspace(&lexicon).reading, "");
    assert_eq!(live.view().mode, SessionMode::Direct);
}

#[test]
fn backspace_deletes_pending_romaji_before_committed_kana() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kyouk");
    assert_eq!(live.view().reading, "きょう");
    assert_eq!(live.view().pending_romaji, "k");

    let view = live.backspace(&lexicon);
    assert_eq!(view.reading, "きょう");
    assert_eq!(view.pending_romaji, "");
    let view = live.backspace(&lexicon);
    assert_eq!(view.reading, "きょ");
}

#[test]
fn hiragana_backspace_option_switches_to_raw_romaji_backspace() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::with_options(SessionOptions {
        hiragana_backspace: false,
        ..SessionOptions::default()
    });
    type_ascii_runs(&mut live, &lexicon, "ka");
    assert_eq!(live.view().reading, "か");

    let view = live.backspace(&lexicon);
    assert_eq!(view.reading, "");
    assert_eq!(view.pending_romaji, "k");
}

#[test]
fn raw_backspace_at_mid_preedit_deletes_before_the_cursor() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::with_options(SessionOptions {
        hiragana_backspace: false,
        ..SessionOptions::default()
    });
    type_ascii_runs(&mut live, &lexicon, "rust");
    assert_eq!(live.view().reading, "rust");
    live.move_cursor(-1, &lexicon);
    assert_eq!(live.view().cursor_char, 3);

    let view = live.backspace(&lexicon);
    assert_eq!(view.reading, "rut");
    assert_eq!(view.cursor_char, 2);
}

#[test]
fn backspace_deletes_ascii_inside_english_spans() {
    let lexicon = session_dictionary();

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "rust");
    assert_eq!(live.view().reading, "rust");
    assert_eq!(live.backspace(&lexicon).reading, "rus");

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "rustno");
    assert_eq!(live.view().reading, "rustの");
    assert_eq!(live.backspace(&lexicon).reading, "rust");
    assert_eq!(live.backspace(&lexicon).reading, "rus");
}

#[test]
fn fresh_neural_surface_preserves_nonfirst_focus_and_commits_without_correction() {
    let lexicon = session_dictionary();
    let mut live = LiveSession::new();
    live.push_kana("きょうはあめ", &lexicon);
    live.convert(&lexicon);
    let before = live.next_segment();
    assert_eq!(before.focused_segment, 1);
    assert!(live.apply_neural_result(before.revision, "今日は雨が降る".into()));
    let after = live.view();
    assert_eq!(after.focused_segment, before.focused_segment);
    assert_eq!(after.segments, before.segments);
    assert_eq!(after.candidates, before.candidates);
    assert_eq!(after.display_text, "今日は雨が降る");
    let commit = live.commit();
    assert_eq!(commit.text, "今日は雨が降る");
    assert_eq!(commit.reading, "きょうはあめ");
    assert!(!commit.was_corrected);
}

#[test]
fn dynamic_entries_are_injected_at_every_character_boundary_and_win_top_conversion() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("きょう", "今日", 1, 1, 0);
    lexicon.insert("です", "です", 2, 2, 0);
    let dynamic_entries = vec![
        DynamicEntry {
            reading: "いちがつついたち".into(),
            surface: "1月1日".into(),
            lid: 7,
            rid: 7,
            cost: 0,
        },
        DynamicEntry {
            reading: "こたは".into(),
            surface: "湖多葉".into(),
            lid: 8,
            rid: 8,
            cost: 0,
        },
    ];

    let paths = Lattice.convert_nbest(
        &lexicon,
        "きょういちがつついたちです",
        1,
        ConvertOptions {
            dynamic_entries: dynamic_entries.clone(),
            ..Default::default()
        },
    );
    assert_eq!(paths[0].surface, "今日1月1日です");
    let date = paths[0]
        .nodes
        .iter()
        .find(|node| node.surface == "1月1日")
        .expect("dynamic entry node");
    assert!(!date.is_unknown);
    assert_eq!((date.lid, date.rid, date.word_cost), (7, 7, 0));

    let paths = Lattice.convert_nbest(
        &lexicon,
        "こたは",
        1,
        ConvertOptions {
            dynamic_entries,
            ..Default::default()
        },
    );
    assert_eq!(paths[0].surface, "湖多葉");
    assert_eq!(paths[0].nodes.len(), 1);
    assert_eq!(paths[0].nodes[0].surface, "湖多葉");
}

#[test]
fn mid_preedit_delete_forward_insert_and_convert() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("あしたえいが", "明日映画", 1, 1, 0);
    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "ashitaeika");
    assert_eq!(live.view().reading, "あしたえいか");

    let view = live.move_cursor(-1, &lexicon);
    assert_eq!(view.display_text, "あしたえいか");
    assert_eq!(view.cursor_char, 5);
    let view = live.delete_forward(&lexicon);
    assert_eq!(view.reading, "あしたえい");
    assert_eq!(view.display_text, "あしたえい");
    type_ascii_runs(&mut live, &lexicon, "ga");
    assert_eq!(live.view().reading, "あしたえいが");

    live.cursor_end(&lexicon);
    let view = live.convert(&lexicon);
    assert_eq!(view.display_text, "明日映画");
    assert_eq!(view.cursor_char, view.display_text.chars().count());
}

#[test]
fn cursor_home_allows_prefix_insert_and_commit() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("です", &lexicon);

    let view = live.cursor_home(&lexicon);
    assert_eq!(view.mode, SessionMode::LiveComposing);
    assert_eq!(view.display_text, "です");
    assert_eq!(view.cursor_char, 0);

    let view = live.push_kana("はい", &lexicon);
    assert_eq!(view.reading, "はいです");
    assert_eq!(view.display_text, "はいです");
    assert_eq!(view.cursor_char, 2);

    let commit = live.commit();
    assert_eq!(commit.text, "はいです");
    assert_eq!(commit.reading, "はいです");
}

#[test]
fn cursor_navigation_clamps_and_empty_forward_delete_is_noop() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("あい", &lexicon);
    let at_end = live.view();
    let unchanged = live.delete_forward(&lexicon);
    assert_eq!(unchanged.display_text, at_end.display_text);
    assert_eq!(unchanged.cursor_char, at_end.cursor_char);

    let view = live.move_cursor(-100, &lexicon);
    assert_eq!(view.cursor_char, 0);
    assert_eq!(view.display_text, "あい");
    let view = live.move_cursor(-1, &lexicon);
    assert_eq!(view.cursor_char, 0);

    let view = live.move_cursor(100, &lexicon);
    assert_eq!(view.display_text, "あい");
    assert_eq!(view.cursor_char, 2);
    let view = live.move_cursor(1, &lexicon);
    assert_eq!(view.cursor_char, 2);
    assert!(view.cursor_char <= view.display_text.chars().count());
}

#[test]
fn typing_ascii_at_caret_inserts_before_tail() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    live.push_kana("えいか", &lexicon);
    live.move_cursor(-1, &lexicon);

    type_ascii_runs(&mut live, &lexicon, "ga");
    let view = live.view();
    assert_eq!(view.reading, "えいがか");
    assert_eq!(view.display_text, "えいがか");
    assert_eq!(view.cursor_char, 3);

    let commit = live.commit();
    assert_eq!(commit.text, "えいがか");
    assert_eq!(commit.reading, "えいがか");
}

#[test]
fn commit_while_mid_preedit_uses_unified_sentence_conversion() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("はいです", "ハイデス", 1, 1, 0);
    let mut live = LiveSession::new();
    live.push_kana("です", &lexicon);
    live.cursor_home(&lexicon);
    live.push_kana("はい", &lexicon);

    assert_eq!(live.view().display_text, "はいです");
    let commit = live.commit();
    assert_eq!(commit.text, "ハイデス");
    assert_eq!(commit.reading, "はいです");
}

fn single_kana_regression_lexicon() -> MemoryLexicon {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface, cost) in [
        ("に", "2", 0),
        ("に", "二", 10),
        ("ご", "5", 0),
        ("ご", "後", 10),
        ("た", "他", 0),
        ("そ", "祖", 0),
        ("え", "絵", 0),
        ("こ", "子", 0),
        ("ぴ", "日", 0),
        ("め", "目", 0),
        ("め", "芽", 10),
        ("て", "て", 0),
        ("て", "手", 10),
        ("き", "気", 0),
        ("き", "木", 10),
        ("ひ", "日", 0),
        ("ひ", "火", 10),
    ] {
        lexicon.insert(reading, surface, 1, 1, cost);
    }
    lexicon
}

#[test]
fn protected_single_kana_lattice_keeps_hiragana_first_and_alternatives_available() {
    let lexicon = single_kana_regression_lexicon();
    for (reading, blocked) in [
        ("に", "2"),
        ("ご", "5"),
        ("た", "他"),
        ("そ", "祖"),
        ("え", "絵"),
        ("こ", "子"),
        ("ぴ", "日"),
    ] {
        let paths = Lattice.convert_nbest(&lexicon, reading, 8, ConvertOptions::default());
        assert_eq!(paths[0].surface, reading, "{reading} must stay literal");
        assert!(
            paths.iter().any(|path| path.surface == blocked),
            "{reading} lost alternative {blocked}"
        );
    }

    let paths = Lattice.convert_nbest(&lexicon, "め", 4, ConvertOptions::default());
    assert_eq!(paths[0].surface, "目");
    assert!(paths.iter().any(|path| path.surface == "め"));
}

#[test]
fn explicit_single_kana_history_and_dynamic_entries_can_still_win() {
    let lexicon = single_kana_regression_lexicon();
    let mut boosts = HistoryBoosts::new();
    boosts.insert(("に".to_owned(), "2".to_owned()), -11_860);
    let dynamic_entries = vec![DynamicEntry {
        reading: "に".to_owned(),
        surface: "2".to_owned(),
        lid: 1,
        rid: 1,
        cost: -9_000,
    }];
    let paths = Lattice.convert_nbest(
        &lexicon,
        "に",
        4,
        ConvertOptions {
            history_boosts: Some(&boosts),
            dynamic_entries,
            ..ConvertOptions::default()
        },
    );
    assert_eq!(paths[0].surface, "2");
    assert!(paths.iter().any(|path| path.surface == "に"));
}

#[test]
fn live_single_kana_commits_hiragana_but_space_converts_common_nouns() {
    let lexicon = single_kana_regression_lexicon();
    for reading in ["に", "ご", "た", "そ", "え"] {
        let mut live = LiveSession::new();
        let view = live.push_kana(reading, &lexicon);
        assert_eq!(view.display_text, reading, "live preedit for {reading}");
        assert_eq!(view.candidates[0], reading);
        let commit = live.commit();
        assert_eq!(commit.text, reading, "direct commit for {reading}");

        let mut live = LiveSession::new();
        live.push_kana(reading, &lexicon);
        let selecting = live.convert(&lexicon);
        assert_eq!(
            selecting.display_text, reading,
            "space conversion for {reading}"
        );
    }

    for (reading, converted) in [("め", "目"), ("て", "手"), ("き", "気"), ("ひ", "日")] {
        let mut live = LiveSession::new();
        let view = live.push_kana(reading, &lexicon);
        assert_eq!(view.display_text, reading, "live preedit for {reading}");
        let selecting = live.convert(&lexicon);
        assert_eq!(
            selecting.display_text, converted,
            "space conversion for {reading}"
        );
    }
}

#[test]
fn live_ascii_prefix_single_kana_does_not_convert_in_preedit() {
    let mut lexicon = single_kana_regression_lexicon();
    lexicon.insert("え", "絵", 1, 1, 0);
    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "1,000e");
    assert_eq!(live.view().display_text, "1,000え");
    type_ascii_runs(&mut live, &lexicon, "n");
    let view = live.view();
    assert_eq!(view.display_text, "1,000えn");
    assert!(!view.display_text.contains('絵'));
    let commit = live.commit();
    assert!(commit.text.starts_with("1,000え"), "got {}", commit.text);
    assert!(!commit.text.contains('絵'));
}

fn japanese_lexicon() -> MemoryLexicon {
    let mut dict = MemoryLexicon::new();
    dict.insert("にち", "日", 2011, 2011, 1800);
    dict
}

#[test]
fn dates_and_counters_preserve_style_and_boundaries() {
    let dict = japanese_lexicon();
    for (reading, expected, kanji) in [
        (
            "にせんにじゅうよねんしがつはつか",
            "2024年4月20日",
            "二〇二四年四月二十日",
        ),
        ("じゅうにがつさんじゅうにち", "12月30日", "十二月三十日"),
        ("はっぴゃくにじゅうごてん", "825点", "八百二十五点"),
        ("１１がつみっか", "１１月３日", "十一月三日"),
        ("6月ついたち", "6月1日", "六月一日"),
    ] {
        let paths = Lattice.convert_nbest(&dict, reading, 8, Default::default());
        assert_eq!(paths[0].surface, expected);
        assert!(!paths[0].nodes[0].is_unknown);
        assert!(paths.iter().any(|p| p.surface == kanji));
        assert!(
            paths
                .iter()
                .any(|p| p.surface == kotoha_core::to_fullwidth(expected))
        );
        assert_eq!(
            Lattice.convert_nbest(&dict, reading, 1, Default::default())[0],
            paths[0]
        );
        let forced = Lattice.convert_nbest(
            &dict,
            reading,
            3,
            ConvertOptions {
                prefix_constraint: Some(kanji),
                ..Default::default()
            },
        );
        assert_eq!(forced[0].surface, kanji);
    }
    let month = "ごがつ";
    let date = format!("{month}むいか");
    let split = Lattice.convert_nbest(
        &dict,
        &date,
        5,
        ConvertOptions {
            forced_boundaries: &[month.len()],
            ..Default::default()
        },
    );
    assert!(!split.is_empty());
    for p in &split {
        assert_path(&dict, &date, p, &[month.len()]);
    }
    for reading in ["0007ねん", "13がつ", "32にち", "12345てん"] {
        let result = Lattice.convert_nbest(&dict, reading, 1, Default::default());
        // The literal number may still combine with a dictionary counter.
        assert!(result[0].nodes.iter().all(|n| n.lid != 2044));
        assert!(
            result[0]
                .surface
                .starts_with(reading.trim_end_matches(|c: char| !c.is_ascii_digit()))
        );
    }
}

#[test]
fn loanwords_and_initialisms_do_not_absorb_particles() {
    let mut dict = japanese_lexicon();
    dict.insert("・", "・", 2644, 2644, 100);
    dict.insert("が", "が", 369, 369, 0);
    dict.insert("(", "(", 2656, 2656, 500);
    dict.insert(")", ")", 2655, 2655, 500);
    let paths = Lattice.convert_nbest(
        &dict,
        "・ふぃれーらが（えーびーわん）",
        3,
        Default::default(),
    );
    assert_eq!(paths[0].surface, "・フィレーラが（AB1）");
    assert!(paths[0].nodes[1].is_unknown);
    assert!(
        paths
            .iter()
            .any(|p| p.surface == "・フィレーラが（ＡＢ１）")
    );
    assert!(
        paths[0]
            .nodes
            .iter()
            .any(|n| n.surface == "（" && n.lid == 2656)
    );
}

#[test]
fn lexical_preferences_remain_overridable_and_keep_alternatives() {
    let mut dict = japanese_lexicon();
    dict.insert("べるが", "ベルが", 1, 1, 100);
    dict.insert("なる", "なる", 2, 2, 300);
    dict.insert("なる", "鳴る", 2, 2, 1000);
    let reading = "べるがなる";
    let paths = Lattice.convert_nbest(&dict, reading, 2, Default::default());
    assert_eq!(paths[0].surface, "ベルが鳴る");
    assert_eq!(paths[1].surface, "ベルがなる");
    let boosts = HashMap::from([(("なる".to_owned(), "なる".to_owned()), -4000)]);
    let boosted = Lattice.convert_nbest(
        &dict,
        reading,
        1,
        ConvertOptions {
            history_boosts: Some(&boosts),
            ..Default::default()
        },
    );
    assert_eq!(boosted[0].surface, "ベルがなる");
    assert_eq!(
        Lattice.convert_nbest(&dict, "なる", 1, Default::default())[0].surface,
        "なる"
    );
}

#[test]
fn english_detected_words_also_offer_their_kana_candidates() {
    let mut lexicon = MemoryLexicon::new();
    for (reading, surface) in [
        ("いめ", "いめ"),
        ("いめ", "位目"),
        ("ぶん", "文"),
        ("ぶん", "分"),
        ("に", "に"),
    ] {
        lexicon.insert(reading, surface, 1, 1, 0);
    }

    // The ASCII spelling stays first, its acronym second, and the romaji
    // reading of the same letters is still selectable.
    for (input, kana, katakana) in [
        ("ime", "いめ", "イメ"),
        ("github", "ぎてゅb", "ギテュb"),
        ("bun", "ぶん", "ブン"),
        ("kotoha", "ことは", "コトハ"),
        ("api", "あぴ", "アピ"),
    ] {
        let mut live = LiveSession::new();
        for ch in input.chars() {
            live.push_ascii(ch, &lexicon);
        }
        let typed = live.view();
        assert_eq!(typed.reading, input, "{input}");
        assert_eq!(typed.candidates[0], input, "{input}");
        for candidate in [kana, katakana] {
            assert!(
                typed.candidates.iter().any(|item| item == candidate),
                "{input} live candidates miss {candidate}: {:?}",
                typed.candidates
            );
        }

        let converted = live.convert(&lexicon);
        assert_eq!(converted.mode, SessionMode::Selecting);
        assert_eq!(converted.candidates[0], input, "{input}");
        for candidate in [kana, katakana] {
            assert!(
                converted.candidates.iter().any(|item| item == candidate),
                "{input} selected candidates miss {candidate}: {:?}",
                converted.candidates
            );
        }
    }

    // A dictionary lookup on the kana reading still reaches kanji.
    let mut live = LiveSession::new();
    for ch in "bun".chars() {
        live.push_ascii(ch, &lexicon);
    }
    live.convert(&lexicon);
    for kanji in ["文", "分"] {
        assert!(
            live.view().candidates.iter().any(|item| item == kanji),
            "bun misses {kanji}: {:?}",
            live.view().candidates
        );
    }
    assert_eq!(live.commit().text, "bun");

    // Multi-segment selection keeps the kana candidate on the ASCII segment.
    let mut live = LiveSession::new();
    for ch in "githubni".chars() {
        live.push_ascii(ch, &lexicon);
    }
    let converted = live.convert(&lexicon);
    assert_eq!(converted.segments.len(), 2);
    assert_eq!(converted.segments[0].reading, "github");
    assert_eq!(converted.candidates[0], "github");
    for candidate in ["ぎてゅb", "ギテュb"] {
        assert!(
            converted.candidates.iter().any(|item| item == candidate),
            "githubni misses {candidate}: {:?}",
            converted.candidates
        );
    }
}

#[test]
fn mid_preedit_cursor_keeps_reading_display_and_exact_caret() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("きょう", "今日", 1, 1, 0);
    lexicon.insert("は", "は", 1, 1, 0);
    lexicon.insert("あめ", "雨", 1, 1, 0);
    lexicon.insert("きょ", "虚", 1, 1, 0);
    lexicon.insert("う", "右", 1, 1, 0);
    lexicon.insert("は", "派", 1, 1, 100);
    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kyouhaame");
    assert_eq!(live.view().display_text, "今日は雨");
    assert_eq!(live.view().cursor_char, 4);

    let home = live.cursor_home(&lexicon);
    assert_eq!(home.display_text, "きょうはあめ");
    assert_eq!(home.cursor_char, 0);

    let after_right = live.move_cursor(2, &lexicon);
    assert_eq!(after_right.display_text, "きょうはあめ");
    assert_eq!(after_right.cursor_char, 2);
    assert_eq!(after_right.segments.len(), 1);
    assert_eq!(after_right.segments[0].surface, "きょうはあめ");

    let after_delete = live.delete_forward(&lexicon);
    assert_eq!(after_delete.display_text, "きょはあめ");
    assert_eq!(after_delete.cursor_char, 2);

    let at_end = live.cursor_end(&lexicon);
    assert_eq!(at_end.display_text, "虚は雨");
    assert_eq!(at_end.cursor_char, 3);
}

#[test]
fn hiragana_backspace_preserves_raw_ascii_for_palatal_and_multi_kana_units() {
    let lexicon = MemoryLexicon::new();
    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kya");
    let erased = live.backspace(&lexicon);
    assert_eq!(erased.reading, "き");
    assert_eq!(erased.raw_ascii, "ki");

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "kyou");
    let step1 = live.backspace(&lexicon);
    assert_eq!(step1.reading, "きょ");
    assert_eq!(step1.raw_ascii, "kyo");
    let step2 = live.backspace(&lexicon);
    assert_eq!(step2.reading, "き");
    assert_eq!(step2.raw_ascii, "ki");
    let step3 = live.backspace(&lexicon);
    assert_eq!(step3.reading, "");
    assert_eq!(step3.raw_ascii, "");
    assert_eq!(step3.mode, SessionMode::Direct);
}

#[test]
fn hex_literal_stays_single_segment_without_kana_candidates() {
    let mut lexicon = MemoryLexicon::new();
    lexicon.insert("0", "0", 1, 1, 0);
    let paths = Lattice.convert_nbest(&lexicon, "0xff", 4, ConvertOptions::default());
    assert_eq!(paths[0].surface, "0xff");
    assert_eq!(paths[0].nodes.len(), 1);

    let mut live = LiveSession::new();
    type_ascii_runs(&mut live, &lexicon, "0xff");
    let converted = live.convert(&lexicon);
    assert_eq!(converted.segments.len(), 1);
    assert_eq!(converted.segments[0].reading, "0xff");
    assert_eq!(converted.candidates[0], "0xff");
    for bogus in ["0xっf", "0xッf"] {
        assert!(
            !converted.candidates.iter().any(|item| item == bogus),
            "unexpected bogus candidate {bogus} in {:?}",
            converted.candidates
        );
    }
}
