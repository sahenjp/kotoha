//! Built-in lightweight embeddings for next-word and suffix prediction.

use std::collections::{HashMap, HashSet};

pub const EMBED_DIM: usize = 64;

const CONTEXT_CHARS: usize = 96;
const PROJECTION_PINS: usize = 8;
const CONTEXT_MATCH_BONUS: f32 = 0.65;
const PREFIX_MATCH_BONUS: f32 = 0.55;
const SEMANTIC_THRESHOLD: f32 = 0.10;

#[derive(Debug, Clone, PartialEq)]
pub struct PredictedCompletion {
    pub reading: String,
    pub surface: String,
    pub score: f32,
    pub is_next_word: bool,
}

#[derive(Debug, Clone)]
struct CompletionEntry {
    context: String,
    reading: String,
    surface: String,
    embedding: [f32; EMBED_DIM],
    observations: u32,
    is_next_word: bool,
}

/// A deterministic, dependency-free embedding predictor.
///
/// The built-in vocabulary is intentionally small and curated. Online
/// observations are stored in the same embedding space, so learned bigrams and
/// the static language prior are ranked by one scoring path.
#[derive(Debug, Clone)]
pub struct EmbeddingPredictor {
    entries: Vec<CompletionEntry>,
    index: HashMap<(String, String), usize>,
}

impl Default for EmbeddingPredictor {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddingPredictor {
    pub fn new() -> Self {
        let mut predictor = Self {
            entries: Vec::with_capacity(320),
            index: HashMap::with_capacity(320),
        };
        for &(context, continuations) in NEXT_WORD_GROUPS {
            for &(reading, surface) in continuations {
                predictor.insert_entry(context, reading, surface, true, 0);
            }
        }
        for &(context, reading, surface) in COMPLETION_GROUPS {
            predictor.insert_entry(context, reading, surface, false, 0);
        }
        predictor
    }

    fn insert_entry(
        &mut self,
        context: &str,
        reading: &str,
        surface: &str,
        is_next_word: bool,
        observations: u32,
    ) {
        let key = (reading.to_owned(), surface.to_owned());
        if let Some(&index) = self.index.get(&key) {
            let entry = &mut self.entries[index];
            entry.observations = entry.observations.saturating_add(observations);
            if context.len() > entry.context.len() {
                entry.context = context.to_owned();
                entry.embedding = embed_context(context, surface);
            }
            return;
        }
        let index = self.entries.len();
        self.entries.push(CompletionEntry {
            context: context.to_owned(),
            reading: reading.to_owned(),
            surface: surface.to_owned(),
            embedding: embed_context(context, surface),
            observations,
            is_next_word,
        });
        self.index.insert(key, index);
    }

    /// Learns or reinforces a user transition in the same embedding space.
    pub fn observe_transition(
        &mut self,
        prev_context: &str,
        next_reading: &str,
        next_surface: &str,
    ) {
        if next_reading.is_empty() || next_surface.is_empty() {
            return;
        }
        let key = (next_reading.to_owned(), next_surface.to_owned());
        if let Some(&index) = self.index.get(&key) {
            let entry = &mut self.entries[index];
            entry.observations = entry.observations.saturating_add(1);
            if !prev_context.is_empty()
                && (entry.context.is_empty()
                    || entry.context.len() < prev_context.len() && entry.observations <= 2)
            {
                entry.context = prev_context.to_owned();
                entry.embedding = embed_context(prev_context, next_surface);
            }
            return;
        }
        self.insert_entry(prev_context, next_reading, next_surface, true, 1);
    }

    /// Predicts suffix completions while typing and next words at a boundary.
    pub fn predict(
        &self,
        left_context: &str,
        current_reading: &str,
        current_surface: &str,
        limit: usize,
    ) -> Vec<PredictedCompletion> {
        if limit == 0 || (left_context.is_empty() && current_reading.is_empty()) {
            return Vec::new();
        }

        let mut query_text = String::with_capacity(
            left_context.len() + current_reading.len() + current_surface.len(),
        );
        query_text.push_str(left_context);
        if current_surface.is_empty() {
            query_text.push_str(current_reading);
        } else {
            query_text.push_str(current_surface);
        }
        let query = embed_text(&query_text);
        let next_word_mode = current_reading.is_empty();

        let mut scored = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            let similarity = cosine(&query, &entry.embedding);
            if similarity <= -0.20 {
                continue;
            }

            let context_matches = !entry.context.is_empty()
                && !left_context.is_empty()
                && left_context.ends_with(&entry.context);
            let reverse_context_matches = !entry.context.is_empty()
                && !left_context.is_empty()
                && entry.context.ends_with(left_context);
            let learned_exact = entry.observations > 0 && context_matches;
            let mut prefix_match = false;
            let mut is_next_word = entry.is_next_word;

            if next_word_mode {
                if !entry.is_next_word {
                    continue;
                }
            } else {
                let reading_prefix = entry.reading.len() > current_reading.len()
                    && entry.reading.starts_with(current_reading);
                let surface_prefix = !current_surface.is_empty()
                    && entry.surface.len() > current_surface.len()
                    && entry.surface.starts_with(current_surface);
                prefix_match = reading_prefix || surface_prefix;
                if prefix_match {
                    is_next_word = false;
                }
            }

            let semantic_match = similarity >= SEMANTIC_THRESHOLD
                || context_matches
                || reverse_context_matches
                || learned_exact;
            if !entry.is_next_word && !next_word_mode && !prefix_match {
                continue;
            }
            if !prefix_match && !semantic_match {
                continue;
            }
            if next_word_mode && !semantic_match {
                continue;
            }

            let mut score = similarity;
            if prefix_match {
                score += PREFIX_MATCH_BONUS;
            }
            if context_matches {
                score += CONTEXT_MATCH_BONUS;
            } else if reverse_context_matches {
                score += CONTEXT_MATCH_BONUS * 0.35;
            }
            if learned_exact {
                score += 0.20;
            }
            if entry.observations > 0 {
                score += (entry.observations as f32).ln_1p() * 0.08;
            }
            scored.push((index, score, is_next_word, entry));
        }

        scored.sort_by(
            |(left_index, left_score, _, left), (right_index, right_score, _, right)| {
                right_score
                    .total_cmp(left_score)
                    .then_with(|| left.reading.cmp(&right.reading))
                    .then_with(|| left.surface.cmp(&right.surface))
                    .then_with(|| left_index.cmp(right_index))
            },
        );

        let mut seen = HashSet::new();
        let mut predictions = Vec::with_capacity(limit.min(scored.len()));
        for (_, score, is_next_word, entry) in scored {
            if !seen.insert((entry.reading.as_str(), entry.surface.as_str())) {
                continue;
            }
            predictions.push(PredictedCompletion {
                reading: entry.reading.clone(),
                surface: entry.surface.clone(),
                score,
                is_next_word: next_word_mode || is_next_word,
            });
            if predictions.len() == limit {
                break;
            }
        }
        predictions
    }
}

type NextWordGroup = (&'static str, &'static [(&'static str, &'static str)]);

const NEXT_WORD_GROUPS: &[NextWordGroup] = &[
    (
        "お世話になって",
        &[
            ("おります", "おります"),
            ("いつも", "いつも"),
            ("おりますが", "おりますが"),
        ],
    ),
    (
        "よろしく",
        &[
            ("おねがいします", "お願いします"),
            ("どうぞ", "どうぞ"),
            ("おねがいいたします", "お願いいたします"),
            ("おねがいもうしあげます", "お願い申し上げます"),
        ],
    ),
    (
        "お疲れ様",
        &[
            ("です", "です"),
            ("でした", "でした"),
            ("おつかれさまです", "お疲れ様です"),
            ("さまです", "様です"),
        ],
    ),
    (
        "ありがとう",
        &[
            ("ございます", "ございます"),
            ("ございました", "ございました"),
            ("ね", "ね"),
            ("ございます！", "ございます！"),
        ],
    ),
    (
        "おはよう",
        &[
            ("ございます", "ございます"),
            ("ございました", "ございました"),
            ("ね", "ね"),
        ],
    ),
    (
        "こんにちは",
        &[
            ("きょうは", "今日は"),
            ("みなさん", "皆さん"),
            ("です", "です"),
        ],
    ),
    (
        "こんばんは",
        &[
            ("こんばんは", "こんばんは"),
            ("みなさん", "皆さん"),
            ("です", "です"),
        ],
    ),
    (
        "ご確認",
        &[
            ("おねがいします", "お願いします"),
            ("いたしました", "いたしました"),
            ("ください", "ください"),
            ("のほどおねがいします", "のほどお願いします"),
        ],
    ),
    (
        "確認",
        &[
            ("おねがいします", "お願いします"),
            ("しました", "しました"),
            ("します", "します"),
            ("できました", "できました"),
        ],
    ),
    (
        "修正",
        &[
            ("しました", "しました"),
            ("おねがいします", "お願いします"),
            ("かんりょうしました", "完了しました"),
            ("をすすめます", "を進めます"),
        ],
    ),
    (
        "会議",
        &[
            ("のぎじろく", "の議事録"),
            ("がはじまる", "が始まる"),
            ("にさんかします", "に参加します"),
            ("のしりょう", "の資料"),
        ],
    ),
    (
        "今日の",
        &[
            ("よてい", "予定"),
            ("てんき", "天気"),
            ("ゆうはん", "夕飯"),
            ("かいぎ", "会議"),
        ],
    ),
    (
        "明日の",
        &[
            ("よてい", "予定"),
            ("かいぎ", "会議"),
            ("てんき", "天気"),
            ("ばんごはん", "晩ご飯"),
        ],
    ),
    (
        "問題",
        &[
            ("ないです", "ないです"),
            ("ありません", "ありません"),
            ("をかいけつ", "を解決"),
            ("なさそうです", "なさそうです"),
        ],
    ),
    (
        "テストが",
        &[
            ("とおった", "通った"),
            ("しっぱいした", "失敗した"),
            ("おわった", "終わった"),
            ("こけた", "コケた"),
        ],
    ),
    (
        "gitで",
        &[
            ("こみっとする", "コミットする"),
            ("ぷっしゅする", "プッシュする"),
            ("まーじする", "マージする"),
            ("ぶらんちをきる", "ブランチを切る"),
        ],
    ),
    (
        "レビュー",
        &[
            ("おねがいします", "お願いします"),
            ("ありがとうございます", "ありがとうございます"),
            ("をおわらせました", "を終わらせました"),
            ("してください", "してください"),
        ],
    ),
    (
        "エラーが",
        &[
            ("でました", "出ました"),
            ("かいしょうしました", "解消しました"),
            ("おきています", "起きています"),
            ("なおりました", "直りました"),
        ],
    ),
    (
        "ビルドが",
        &[
            ("とおりました", "通りました"),
            ("おちました", "落ちました"),
            ("せいこうしました", "成功しました"),
            ("しっぱいしました", "失敗しました"),
        ],
    ),
    (
        "デプロイ",
        &[
            ("しました", "しました"),
            ("おねがいします", "お願いします"),
            ("かんりょうです", "完了です"),
        ],
    ),
    (
        "今",
        &[
            ("むかってます", "向かってます"),
            ("かえります", "帰ります"),
            ("すぐいきます", "すぐ行きます"),
            ("てをついています", "手を付けています"),
        ],
    ),
    (
        "ラーメン",
        &[
            ("たべたい", "食べたい"),
            ("おいしかった", "美味しかった"),
            ("にいきたい", "に行きたい"),
        ],
    ),
    (
        "コーヒー",
        &[
            ("のみたい", "飲みたい"),
            ("いれた", "淹れた"),
            ("をかいました", "を買いました"),
        ],
    ),
    (
        "今日は",
        &[
            ("いいてんきですね", "いい天気ですね"),
            ("ありがとうございました", "ありがとうございました"),
            ("つかれました", "疲れました"),
            ("おつかれさまでした", "お疲れ様でした"),
        ],
    ),
    (
        "明日は",
        &[
            ("よろしくおねがいします", "よろしくお願いします"),
            ("やすみです", "休みです"),
            ("はやいです", "早いです"),
            ("あめらしいです", "雨らしいです"),
        ],
    ),
    (
        "それは",
        &[
            ("そうです", "そうです"),
            ("いいですね", "いいですね"),
            ("たしかに", "確かに"),
        ],
    ),
    (
        "これは",
        &[
            ("いいですね", "いいですね"),
            ("つかえます", "使えます"),
            ("ためになります", "ためになります"),
        ],
    ),
    (
        "私は",
        &[
            ("おもいます", "思います"),
            ("いきます", "行きます"),
            ("やります", "やります"),
            ("かんがえています", "考えています"),
        ],
    ),
    (
        "あとで",
        &[
            ("かえします", "返します"),
            ("みます", "見ます"),
            ("れんらくします", "連絡します"),
        ],
    ),
    (
        "今から",
        &[
            ("いきます", "行きます"),
            ("はじめます", "始めます"),
            ("むかいます", "向かいます"),
        ],
    ),
    (
        "すみません",
        &[
            ("おねがいします", "お願いします"),
            ("ありがとうございます", "ありがとうございます"),
            ("ちょっといいですか", "ちょっといいですか"),
            ("みていただけますか", "見ていただけますか"),
        ],
    ),
    (
        "ごめんなさい",
        &[
            ("ちょっと", "ちょっと"),
            ("ありがとう", "ありがとう"),
            ("おくれます", "遅れます"),
        ],
    ),
    (
        "了解です",
        &[
            ("ありがとうございます", "ありがとうございます"),
            ("すすめます", "進めます"),
            ("はい", "はい"),
        ],
    ),
    (
        "大丈夫",
        &[
            ("です", "です"),
            ("ですよ", "ですよ"),
            ("だとおもいます", "だと思います"),
            ("そうです", "そうです"),
        ],
    ),
    (
        "お願い",
        &[
            ("します", "します"),
            ("いたします", "いたします"),
            ("できますか", "できますか"),
        ],
    ),
    (
        "無理",
        &[
            ("しないで", "しないで"),
            ("ですかね", "ですかね"),
            ("そうです", "そうです"),
        ],
    ),
    (
        "多分",
        &[
            ("だいじょうぶです", "大丈夫です"),
            ("できます", "できます"),
            ("あとで", "あとで"),
        ],
    ),
    (
        "たぶん",
        &[
            ("だいじょうぶです", "大丈夫です"),
            ("いけます", "いけます"),
            ("そうです", "そうです"),
        ],
    ),
    (
        "良ければ",
        &[
            ("おねがいします", "お願いします"),
            ("みてください", "見てください"),
            ("ごらんください", "ご覧ください"),
        ],
    ),
    (
        "もしよければ",
        &[
            ("おねがいします", "お願いします"),
            ("どうぞ", "どうぞ"),
            ("おてすきのときに", "お手隙のときに"),
        ],
    ),
    (
        "後ほど",
        &[
            ("れんらくします", "連絡します"),
            ("かくにんします", "確認します"),
            ("おくります", "送ります"),
        ],
    ),
    (
        "先ほど",
        &[
            ("おくりました", "送りました"),
            ("れんらくしました", "連絡しました"),
            ("かくにんしました", "確認しました"),
        ],
    ),
    (
        "来週の",
        &[
            ("かいぎ", "会議"),
            ("よてい", "予定"),
            ("しめきり", "締め切り"),
        ],
    ),
    (
        "今週の",
        &[
            ("よてい", "予定"),
            ("かいぎ", "会議"),
            ("しめきり", "締め切り"),
        ],
    ),
    (
        "月末の",
        &[
            ("しめきり", "締め切り"),
            ("れんらく", "連絡"),
            ("しりょう", "資料"),
        ],
    ),
    (
        "締め切り",
        &[
            ("までに", "までに"),
            ("はいつ", "はいつ"),
            ("をかくにん", "を確認"),
        ],
    ),
    (
        "資料を",
        &[
            ("おくりました", "送りました"),
            ("かくにんしてください", "確認してください"),
            ("つくりました", "作りました"),
            ("なおしました", "直しました"),
        ],
    ),
    (
        "データを",
        &[
            ("かくにんしました", "確認しました"),
            ("おくりました", "送りました"),
            ("せいりしました", "整理しました"),
        ],
    ),
    (
        "メールを",
        &[
            ("おくりました", "送りました"),
            ("かくにんしました", "確認しました"),
            ("へんじします", "返信します"),
        ],
    ),
    (
        "電話",
        &[
            ("します", "します"),
            ("してください", "してください"),
            ("がかかってきました", "がかかってきました"),
        ],
    ),
    (
        "外出",
        &[
            ("しています", "しています"),
            ("からもどります", "から戻ります"),
            ("ちゅうです", "中です"),
        ],
    ),
    (
        "休憩",
        &[
            ("します", "します"),
            ("ちゅうです", "中です"),
            ("にいきます", "に行きます"),
        ],
    ),
    (
        "残業",
        &[
            ("しています", "しています"),
            ("になりそうです", "になりそうです"),
            ("はなしです", "はなしです"),
        ],
    ),
    (
        "通勤",
        &[
            ("ちゅうです", "中です"),
            ("におくれます", "に遅れます"),
            ("でつかれました", "で疲れました"),
        ],
    ),
    (
        "家に",
        &[
            ("かえります", "帰ります"),
            ("つきました", "着きました"),
            ("います", "います"),
        ],
    ),
    (
        "駅に",
        &[
            ("つきました", "着きました"),
            ("いきます", "行きます"),
            ("むかっています", "向かっています"),
        ],
    ),
    (
        "雨が",
        &[
            ("ふっています", "降っています"),
            ("やみました", "止みました"),
            ("つよいです", "強いです"),
        ],
    ),
    (
        "暑い",
        &[
            ("ですね", "ですね"),
            ("のでつかれました", "ので疲れました"),
            ("ひですね", "日ですね"),
        ],
    ),
    (
        "寒い",
        &[
            ("ですね", "ですね"),
            ("のでぬくくしてください", "ので温くしてください"),
            ("ひですね", "日ですね"),
        ],
    ),
    (
        "疲れた",
        &[
            ("のでやすみます", "ので休みます"),
            ("ね", "ね"),
            ("のできょうはかえります", "ので今日は帰ります"),
        ],
    ),
    (
        "眠い",
        &[("です", "です"), ("のでねます", "ので寝ます"), ("ね", "ね")],
    ),
    (
        "お腹が",
        &[
            ("すきました", "空きました"),
            ("いたいです", "痛いです"),
            ("いっぱいです", "いっぱいです"),
        ],
    ),
    (
        "映画を",
        &[
            ("みました", "見ました"),
            ("みたいです", "見たいです"),
            ("みにいきます", "見に行きます"),
        ],
    ),
    (
        "本を",
        &[
            ("よみました", "読みました"),
            ("よみたいです", "読みたいです"),
            ("かいました", "買いました"),
        ],
    ),
    (
        "音楽を",
        &[
            ("きいています", "聴いています"),
            ("ききたいです", "聴きたいです"),
            ("かけました", "かけました"),
        ],
    ),
    (
        "ゲームを",
        &[
            ("しています", "しています"),
            ("やりたいです", "やりたいです"),
            ("かいました", "買いました"),
        ],
    ),
    (
        "旅行に",
        &[
            ("いきたいです", "行きたいです"),
            ("いってきます", "行ってきます"),
            ("いきました", "行きました"),
        ],
    ),
    (
        "買い物に",
        &[
            ("いきます", "行きます"),
            ("いってきます", "行ってきます"),
            ("いきたいです", "行きたいです"),
        ],
    ),
    (
        "掃除を",
        &[
            ("しました", "しました"),
            ("します", "します"),
            ("おわらせました", "終わらせました"),
        ],
    ),
    (
        "洗濯を",
        &[
            ("しました", "しました"),
            ("します", "します"),
            ("ほしました", "干しました"),
        ],
    ),
    (
        "料理を",
        &[
            ("つくりました", "作りました"),
            ("します", "します"),
            ("たべました", "食べました"),
        ],
    ),
    (
        "勉強を",
        &[
            ("しています", "しています"),
            ("します", "します"),
            ("がんばります", "頑張ります"),
        ],
    ),
    (
        "仕事が",
        &[
            ("おわりました", "終わりました"),
            ("いそがしいです", "忙しいです"),
            ("たまっています", "溜まっています"),
            ("すすんでいます", "進んでいます"),
        ],
    ),
    (
        "コードを",
        &[
            ("かきました", "書きました"),
            ("なおしました", "直しました"),
            ("れびゅーしました", "レビューしました"),
            ("ていこうしました", "提出しました"),
        ],
    ),
    (
        "ドキュメントを",
        &[
            ("かきました", "書きました"),
            ("こうしんしました", "更新しました"),
            ("かくにんしてください", "確認してください"),
        ],
    ),
    (
        "バグを",
        &[
            ("なおしました", "直しました"),
            ("みつけました", "見つけました"),
            ("さいげんしました", "再現しました"),
        ],
    ),
    (
        "テストを",
        &[
            ("ついかしました", "追加しました"),
            ("じっこうしました", "実行しました"),
            ("なおしました", "直しました"),
        ],
    ),
    (
        "Rustで",
        &[
            ("じっそうしました", "実装しました"),
            ("かきました", "書きました"),
            ("さいこうかしました", "最適化しました"),
        ],
    ),
    (
        "Pythonで",
        &[
            ("じっそうしました", "実装しました"),
            ("かきました", "書きました"),
            ("しょりしました", "処理しました"),
        ],
    ),
    (
        "サーバーが",
        &[
            ("おちています", "落ちています"),
            ("ふっきしました", "復旧しました"),
            ("おもいです", "重いです"),
        ],
    ),
];

const COMPLETION_GROUPS: &[(&str, &str, &str)] = &[
    ("よろしく", "よろしくおねがいします", "よろしくお願いします"),
    (
        "よろしく",
        "よろしくおねがいいたします",
        "よろしくお願いいたします",
    ),
    ("おつかれさま", "おつかれさまです", "お疲れ様です"),
    ("おつかれさま", "おつかれさまでした", "お疲れ様でした"),
    ("ありがとう", "ありがとうございます", "ありがとうございます"),
    (
        "ありがとう",
        "ありがとうございました",
        "ありがとうございました",
    ),
    ("おはよう", "おはようございます", "おはようございます"),
    ("こんにち", "こんにちは", "こんにちは"),
    ("こんばん", "こんばんは", "こんばんは"),
    ("おはよ", "おはよう", "おはよう"),
    ("ありがと", "ありがとう", "ありがとう"),
    ("よろし", "よろしく", "よろしく"),
    ("ご確認", "ご確認おねがいします", "ご確認お願いします"),
    ("ご確認", "ご確認ください", "ご確認ください"),
    ("確認", "かくにんしました", "確認しました"),
    ("確認", "かくにんおねがいします", "確認お願いします"),
    ("修正", "しゅうせいしました", "修正しました"),
    ("修正", "しゅうせいかんりょうしました", "修正完了しました"),
    ("テスト", "てすとがとおった", "テストが通った"),
    ("テスト", "てすとをついかしました", "テストを追加しました"),
    ("会議", "かいぎのぎじろく", "会議の議事録"),
    ("会議", "かいぎがはじまります", "会議が始まります"),
    ("今日の", "きょうのよてい", "今日の予定"),
    ("今日の", "きょうのてんき", "今日の天気"),
    ("今日の", "きょうのゆうはん", "今日の夕飯"),
    ("明日の", "あしたのよてい", "明日の予定"),
    ("明日の", "あしたのかいぎ", "明日の会議"),
    ("問題", "もんだいないです", "問題ないです"),
    ("問題", "もんだいありません", "問題ありません"),
    ("レビュー", "れびゅーおねがいします", "レビューお願いします"),
    ("エラー", "えらーがでました", "エラーが出ました"),
    ("ビルド", "びるどがとおりました", "ビルドが通りました"),
    ("デプロイ", "でぷろいしました", "デプロイしました"),
    ("ラーメン", "らーめんたべたい", "ラーメン食べたい"),
    ("コーヒー", "こーひーのみたい", "コーヒー飲みたい"),
    ("今", "いまむかっています", "今向かっています"),
    ("今", "いまかえります", "今帰ります"),
    ("資料", "しりょうをおくりました", "資料を送りました"),
    (
        "ドキュメント",
        "どきゅめんとをこうしんしました",
        "ドキュメントを更新しました",
    ),
    ("バグ", "ばぐをなおしました", "バグを直しました"),
];

fn embed_context(context: &str, surface: &str) -> [f32; EMBED_DIM] {
    let mut text = String::with_capacity(context.len() + surface.len());
    text.push_str(context);
    text.push_str(surface);
    embed_text(&text)
}

fn cosine(left: &[f32; EMBED_DIM], right: &[f32; EMBED_DIM]) -> f32 {
    let mut dot = 0.0;
    for index in 0..EMBED_DIM {
        dot += left[index] * right[index];
    }
    dot
}

fn embed_text(text: &str) -> [f32; EMBED_DIM] {
    let chars: Vec<char> = text
        .chars()
        .rev()
        .take(CONTEXT_CHARS)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut vector = [0.0_f32; EMBED_DIM];
    for index in 0..chars.len() {
        add_projection(&mut vector, hash_ngram(&chars[index..=index], 0x11), 0.30);
        if index + 1 < chars.len() {
            add_projection(
                &mut vector,
                hash_ngram(&chars[index..=index + 1], 0x22),
                0.65,
            );
        }
        if index + 2 < chars.len() {
            add_projection(
                &mut vector,
                hash_ngram(&chars[index..=index + 2], 0x33),
                1.0,
            );
        }
    }

    let mut token = Vec::new();
    for ch in chars.iter().copied().chain(std::iter::once(' ')) {
        if ch.is_alphanumeric() {
            token.push(ch);
            continue;
        }
        if (2..=24).contains(&token.len()) {
            add_projection(&mut vector, hash_ngram(&token, 0x44), 1.25);
        }
        token.clear();
    }

    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

fn hash_ngram(chars: &[char], seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &ch in chars {
        for byte in (ch as u32).to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    splitmix64(hash)
}

fn add_projection(vector: &mut [f32; EMBED_DIM], hash: u64, weight: f32) {
    let mut state = hash;
    for _ in 0..PROJECTION_PINS {
        state = splitmix64(state);
        let dimension = (state as usize) & (EMBED_DIM - 1);
        let sign = if state & 0x100 == 0 { 1.0 } else { -1.0 };
        vector[dimension] += sign * weight;
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn builtin_semantics_predict_next_words() {
        let predictor = EmbeddingPredictor::new();
        let output = predictor.predict("お世話になって", "", "", 4);
        assert_eq!(output[0].surface, "おります");
        assert!(output[0].is_next_word);

        let output = predictor.predict("gitで", "", "", 4);
        assert_eq!(output[0].surface, "コミットする");
        assert!(output.iter().any(|item| item.surface == "プッシュする"));

        let output = predictor.predict("今日の", "", "", 5);
        assert!(output.iter().any(|item| item.surface == "予定"));
        assert!(output.iter().any(|item| item.surface == "天気"));
    }

    #[test]
    fn prefix_predictions_complete_strictly_longer_readings() {
        let predictor = EmbeddingPredictor::new();
        let output = predictor.predict("", "よろしく", "よろしく", 6);
        assert!(
            output
                .iter()
                .any(|item| item.surface == "よろしくお願いします" && !item.is_next_word)
        );
        assert!(
            output
                .iter()
                .filter(|item| !item.is_next_word)
                .all(|item| item.reading.len() > "よろしく".len())
        );
    }

    #[test]
    fn online_observations_are_fused_and_ranked() {
        let mut predictor = EmbeddingPredictor::new();
        predictor.observe_transition("デイリーで", "かくにんする", "確認する");
        predictor.observe_transition("デイリーで", "かくにんする", "確認する");
        let output = predictor.predict("デイリーで", "", "", 4);
        assert!(
            output
                .iter()
                .any(|item| item.surface == "確認する" && item.is_next_word)
        );
    }

    #[test]
    fn builtin_vocabulary_is_large_and_prediction_is_fast() {
        let predictor = EmbeddingPredictor::new();
        assert!(predictor.entries.len() >= 200);
        for _ in 0..20 {
            black_box(predictor.predict("お世話になって", "", "", 8));
        }
        let started = Instant::now();
        const ITERATIONS: usize = 1_000;
        for _ in 0..ITERATIONS {
            black_box(predictor.predict(black_box("お世話になって"), "", "", 8));
        }
        let elapsed = started.elapsed().as_secs_f64() * 1_000_000.0 / ITERATIONS as f64;
        eprintln!("EMBEDDING_PREDICT_AVG_US {elapsed:.3}");
        assert!(elapsed < 200.0, "predictor regression: {elapsed:.3} us");
    }
}
