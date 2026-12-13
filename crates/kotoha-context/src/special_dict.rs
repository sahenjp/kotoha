//! Optional voice actor aliases and Japanese internet expressions.

use kotoha_core::DynamicEntry;

use crate::history::normalize_reading;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecialDictOptions {
    pub seiyuu_aliases: bool,
    pub slang_conversions: bool,
    pub otaku_correction: bool,
}

pub const LOUISE_COPYPASTA: &str = "ルイズ！ルイズ！ルイズ！ルイズぅぅうううわぁああああああああああああああああん！！！
あぁああああ…ああ…あっあっー！あぁああああああ！！！ルイズルイズルイズぅううぁわぁああああ！！！
あぁクンカクンカ！クンカクンカ！スーハースーハー！スーハースーハー！いい匂いだなぁ…くんくん
んはぁっ！ルイズ・フランソワーズ・ル・ブラン・ド・ラ・ヴァリエールたんの桃色ブロンドの髪をクンカクンカしたいお！クンカクンカ！あぁあ！！
間違えた！モフモフしたいお！モフモフ！モフモフ！髪髪モフモフ！カリカリモフモフ…きゅんきゅんきゅい！！
小説12巻のルイズたんかわいかったよぅ！！あぁぁああ…あああ…あっあぁああああ！！ふぁぁあああんんっ！！
アニメ2期決まって良かったねルイズたん！あぁあああああ！かわいい！ルイズたん！かわいい！あっああぁああ！
コミック2巻も発売されて嬉し…いやぁああああああ！！！にゃああああああああん！！ぎゃああああああああ！！
ぐあああああああああああ！！！コミックなんて現実じゃない！！！！あ…小説もアニメもよく考えたら…
ル イ ズ ち ゃ ん は 現実 じ ゃ な い？にゃああああああああああああああああああああ！！
うぁああああああああああ！！そんなぁああああああ！！いやぁぁぁああああああ！！はぁああああああん！！ハルケギニアぁああああ！！
この！ちきしょー！やめてやる！！現実なんかやめ…て…え！？見…てる？表紙絵のルイズちゃんが僕を見てる？
表紙絵のルイズちゃんが僕を見てるぞ！ルイズちゃんが僕を見てるぞ！挿絵のルイズちゃんが僕を見てるぞ！！
アニメのルイズちゃんが僕に話しかけてるぞ！！！良かった…世の中まだまだ捨てたモンじゃないんだねっ！
いやっほぉおおおおおおお！！！僕にはルイズちゃんがいる！！やったよケティ！！ひとりでできるもん！！！
あ、コミックのルイズちゃああああああああああああああん！！いやぁああああああああああああああああ！！！！
あっあんああっああんあアンリエッタ様ぁあ！！シ、シエスタ！！タバサぁああああああ！！！キュルケぇぇえええ！！
ううっうぅうう！！俺の想いよルイズへ届け！！ハルケギニアのルイズへ届け！";

const SEIYUU: &[(&str, &str)] = &[
    ("どやこんが", "水瀬いのり"),
    ("いのりん", "水瀬いのり"),
    ("ざーさん", "花澤香菜"),
    ("あやねる", "佐倉綾音"),
    ("まれいたそ", "内田真礼"),
    ("すみぺ", "上坂すみれ"),
    ("みもりん", "三森すずこ"),
    ("えみつん", "新田恵海"),
    ("うっちー", "内田彩"),
    ("うっちー", "内山昂輝"),
    ("くぎゅ", "釘宮理恵"),
    ("ほっちゃん", "堀江由衣"),
    ("ゆかりん", "田村ゆかり"),
    ("ななさま", "水樹奈々"),
    ("はやみん", "早見沙織"),
    ("りえりー", "高橋李依"),
    ("なおぼう", "東山奈央"),
    ("あかりん", "鬼頭明里"),
    ("へご", "大橋彩香"),
    ("へごちん", "大橋彩香"),
    ("はっしー", "大橋彩香"),
    ("もちょ", "麻倉もも"),
    ("てんちゃん", "雨宮天"),
    ("なんす", "夏川椎菜"),
    ("つぐつぐ", "松岡禎丞"),
    ("ゆーきゃん", "中村悠一"),
    ("つだけん", "津田健次郎"),
    ("しもんぬ", "下野紘"),
    ("みゆきち", "沢城みゆき"),
    ("なんじょるの", "南條愛乃"),
    ("そらまる", "徳井青空"),
    ("くっすん", "楠田亜衣奈"),
    ("りっぴー", "飯田里穂"),
    ("しかこ", "久保ユリカ"),
    ("みっく", "伊藤美来"),
    ("りきゃこ", "逢田梨香子"),
    ("しゅかしゅー", "斉藤朱夏"),
    ("あいきゃん", "小林愛香"),
    ("ふりりん", "降幡愛"),
    ("あんちゃん", "伊波杏樹"),
    ("きんぐ", "高槻かなこ"),
    ("すわわ", "諏訪ななか"),
    ("ありしゃ", "小宮有紗"),
    ("あいにゃ", "鈴木愛奈"),
    ("ともりる", "楠木ともり"),
    ("あぐぽん", "大西亜玖璃"),
    ("かおりん", "前田佳織里"),
    ("さゆりん", "伊達さゆり"),
    ("ひーちゃん", "羊宮妃那"),
    ("まも", "宮野真守"),
    ("かじきゅん", "梶裕貴"),
    ("うめめ", "梅原裕一郎"),
    ("おのだい", "小野大輔"),
    ("かみやん", "神谷浩史"),
    ("すぎた", "杉田智和"),
    ("わかもと", "若本規夫"),
    ("やまちゃん", "山寺宏一"),
    ("あーや", "平野綾"),
    ("みんごす", "今井麻美"),
    ("はらみー", "原由実"),
    ("ぬーさん", "沼倉愛美"),
    ("せりこ", "芹澤優"),
    ("こがちゃん", "古賀葵"),
    ("ここちゃん", "小原好美"),
    ("かやのん", "茅野愛衣"),
    ("たねちゃん", "種田梨沙"),
    ("あすみす", "阿澄佳奈"),
    ("ごっちん", "後藤邑子"),
    ("じゅんじゅん", "福山潤"),
    ("けんしょー", "小野賢章"),
    ("のぶ", "岡本信彦"),
    ("だいき", "山下大輝"),
    ("えぐぅ", "江口拓也"),
    ("おのゆー", "小野友樹"),
    ("すずけん", "鈴村健一"),
    ("てらしー", "寺島拓篤"),
    ("きーやん", "谷山紀章"),
    ("まえぬ", "前野智昭"),
    ("とっしー", "豊永利行"),
    ("ぱるにゃす", "照井春佳"),
    ("るみるみ", "大久保瑠美"),
    ("みかしー", "三上枝織"),
    ("ゆかちん", "大坪由佳"),
    ("あいみん", "愛美"),
    ("くどはる", "工藤晴香"),
    ("ゆっきー", "中島由貴"),
    ("あまねす", "進藤あまね"),
    ("りこち", "小原莉子"),
];

const OTAKU: &[(&str, &[&str])] = &[
    ("おし", &["推し"]),
    ("とうとい", &["尊い"]),
    ("かみかい", &["神回"]),
    ("せいちじゅんれい", &["聖地巡礼"]),
    ("かいしゃくいっち", &["解釈一致"]),
    ("かいしゃくちがい", &["解釈違い"]),
    ("さくがほうかい", &["作画崩壊"]),
    ("げんかいおたく", &["限界オタク"]),
    ("がちこい", &["ガチ恋"]),
    ("しかかたん", &["しか勝たん"]),
    ("てえてえ", &["てぇてぇ", "尊い"]),
    ("わろた", &["ワロタ", "笑った"]),
    ("くさはえる", &["草生える", "笑える"]),
    ("わかりみ", &["わかりみ", "よくわかる"]),
    ("ぬるぽ", &["ぬるぽ", "ガッ"]),
    ("いまきたさんぎょう", &["今北産業"]),
    ("くわしく", &["詳しく"]),
    ("kwsk", &["詳しく"]),
    ("わくてか", &["ワクワク"]),
    ("wktk", &["ワクワク"]),
    ("おまいら", &["お前ら"]),
    ("でゅふふ", &["デュフフ"]),
    ("ぬまる", &["沼る"]),
    ("ばずる", &["バズる"]),
    ("ごいりょく", &["語彙力"]),
    ("そしゃげ", &["ソシャゲ"]),
    ("りせまら", &["リセマラ"]),
    ("てんじょう", &["天井"]),
    ("ばくし", &["爆死"]),
    ("かみがちゃ", &["神ガチャ"]),
    ("しゅんころ", &["瞬殺"]),
    ("ぶっこわれ", &["ぶっ壊れ"]),
    ("おしがつよい", &["推しが強い"]),
];

const PROSE_REWRITES: &[(&str, &str)] = &[
    ("wktk", "わくわく"),
    ("kwsk", "詳しく"),
    ("ktkr", "ついに来た"),
    ("ggrks", "自分で検索して"),
    ("草生える", "笑える"),
    ("わかりみ", "共感"),
    ("てぇてぇ", "尊い"),
    ("ワロタ", "笑った"),
    ("おまいら", "みんな"),
    ("デュフフ", "ふふっ"),
    ("今北産業", "今来たので、要点を教えて"),
];

impl SpecialDictOptions {
    pub fn lookup_candidates(&self, reading: &str) -> Vec<DynamicEntry> {
        let normalized = normalize_reading(reading).to_ascii_lowercase();
        let mut candidates = Vec::new();
        let mut push = |surface: &str, cost| {
            if !candidates
                .iter()
                .any(|entry: &DynamicEntry| entry.surface == surface)
            {
                candidates.push(DynamicEntry {
                    reading: reading.to_owned(),
                    surface: surface.to_owned(),
                    lid: 0,
                    rid: 0,
                    cost,
                });
            }
        };

        if self.seiyuu_aliases {
            for (index, (_, surface)) in SEIYUU
                .iter()
                .filter(|(key, _)| *key == normalized)
                .enumerate()
            {
                push(surface, 2400 + index as i16 * 200);
            }
        }
        if self.slang_conversions {
            match normalized.as_str() {
                "じゃくしゃだんせい" | "弱者男性" => {
                    push("弱者男性", 1800);
                    push("ふにゃおす", 2400);
                    push("ふにゃオス", 2600);
                }
                "ふにゃおす" => {
                    push("ふにゃおす", 1800);
                    push("弱者男性", 2400);
                    push("ふにゃオス", 2600);
                }
                "るいずこぴぺ" => push(LOUISE_COPYPASTA, 1500),
                "るいず" | "るいずぅ" => {
                    push("ルイズ", 1800);
                    push(LOUISE_COPYPASTA, 3200);
                }
                _ => {}
            }
        }
        if self.otaku_correction {
            if let Some((_, surfaces)) = OTAKU.iter().find(|(key, _)| *key == normalized) {
                for (index, surface) in surfaces.iter().enumerate() {
                    push(surface, 2700 + index as i16 * 500);
                }
            }
            if let Some(rewrite) = auto_correct_otaku_prose(reading) {
                push(&rewrite, 3600);
            }
        }
        candidates
    }
}

/// Returns one readable alternative when the prose contains recognized slang.
pub fn auto_correct_otaku_prose(text: &str) -> Option<String> {
    let mut rewritten = String::new();
    let mut cursor = 0;
    while let Some(ch) = text[cursor..].chars().next() {
        let replacement = PROSE_REWRITES.iter().find(|&&(original, _)| {
            let end = cursor + original.len();
            let Some(word) = text.get(cursor..end) else {
                return false;
            };
            if !original.is_ascii() {
                return word == original;
            }
            word.eq_ignore_ascii_case(original)
                && !text[..cursor]
                    .chars()
                    .next_back()
                    .is_some_and(is_ascii_word)
                && !text[end..].chars().next().is_some_and(is_ascii_word)
        });
        if let Some(&(original, replacement)) = replacement {
            rewritten.push_str(replacement);
            cursor += original.len();
        } else {
            rewritten.push(ch);
            cursor += ch.len_utf8();
        }
    }
    (rewritten != text).then_some(rewritten)
}

fn is_ascii_word(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_and_slang_are_independently_toggleable() {
        let defaults = SpecialDictOptions::default();
        for reading in ["うっちー", "るいず", "おし"] {
            assert!(defaults.lookup_candidates(reading).is_empty());
        }
        let mut options = SpecialDictOptions {
            seiyuu_aliases: true,
            slang_conversions: true,
            otaku_correction: true,
        };
        let names = options.lookup_candidates("ウッチー");
        assert_eq!(names[0].surface, "内田彩");
        assert_eq!(names[1].surface, "内山昂輝");
        let louise = options.lookup_candidates("ルイズゥ");
        assert_eq!(louise[0].surface, "ルイズ");
        assert_eq!(louise[1].surface, LOUISE_COPYPASTA);
        assert_eq!(options.lookup_candidates("るいずこぴぺ")[0].cost, 1500);
        assert_eq!(
            options.lookup_candidates("ふにゃオス")[1].surface,
            "弱者男性"
        );
        options.seiyuu_aliases = false;
        options.slang_conversions = false;
        assert!(options.lookup_candidates("うっちー").is_empty());
        assert!(options.lookup_candidates("るいず").is_empty());
        assert_eq!(options.lookup_candidates("オシ")[0].surface, "推し");
        options.otaku_correction = false;
        assert!(options.lookup_candidates("おし").is_empty());
    }

    #[test]
    fn prose_preserves_the_rest_of_the_sentence_and_ascii_identifiers() {
        assert_eq!(
            auto_correct_otaku_prose("WKTKしてたらワロタ。内容をkwsk！"),
            Some("わくわくしてたら笑った。内容を詳しく！".to_owned())
        );
        assert_eq!(auto_correct_otaku_prose("my_wktk_value"), None);
    }
}
