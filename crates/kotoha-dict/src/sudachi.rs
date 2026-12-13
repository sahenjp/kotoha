use crate::{DictError, InputEntry};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{BufRead, BufReader},
    path::Path,
};

// Quoting is recognized only at field boundaries. Retain embedded newlines.
fn record(
    reader: &mut impl BufRead,
    line: &mut String,
    fields: &mut Vec<String>,
) -> Result<bool, DictError> {
    fields.clear();
    let mut field = String::new();
    let mut quoted = false;
    loop {
        line.clear();
        if reader.read_line(line)? == 0 {
            if quoted {
                return Err(DictError::InvalidData(
                    "unterminated Sudachi CSV quote".into(),
                ));
            }
            return Ok(false);
        }
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '"' if quoted && chars.peek() == Some(&'"') => {
                    field.push('"');
                    chars.next();
                }
                '"' if quoted || field.is_empty() => quoted = !quoted,
                ',' if !quoted => fields.push(std::mem::take(&mut field)),
                '\r' | '\n' if !quoted => break,
                _ => field.push(c),
            }
        }
        if !quoted {
            fields.push(field);
            return Ok(true);
        }
    }
}

fn decode(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    let mut rest = s;
    while let Some((head, tail)) = rest.split_once("\\u") {
        result.push_str(head);
        if let Some(c) = tail
            .get(..4)
            .and_then(|v| u32::from_str_radix(v, 16).ok())
            .and_then(char::from_u32)
        {
            result.push(c);
            rest = &tail[4..];
        } else {
            result.push_str("\\u");
            rest = tail;
        }
    }
    result.push_str(rest);
    result
}

// NFC composition on the accepted kana alphabet. Reject orphan marks.
fn reading(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let normalized = match ch {
            'ァ'..='ヶ' | 'ヽ' | 'ヾ' => char::from_u32(ch as u32 - 0x60)?,
            'ぁ'..='ゖ' | 'ゝ' | 'ゞ' | 'ー' => ch,
            '\u{3099}' | '\u{309a}' => {
                let base = out.pop()?;
                match (base, ch) {
                    ('う', '\u{3099}') => 'ゔ',
                    (_, '\u{3099}')
                        if "かきくけこさしすせそたちつてとはひふへほゝ".contains(base) =>
                    {
                        char::from_u32(base as u32 + 1)?
                    }
                    (_, '\u{309a}') if "はひふへほ".contains(base) => {
                        char::from_u32(base as u32 + 2)?
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        out.push(normalized);
    }
    (!out.is_empty()).then_some(out)
}

fn pos(features: &[String], key: &str, default: u16) -> u16 {
    let p: Vec<_> = key.split(',').collect();
    let kind = match &p[..] {
        ["名詞", "普通名詞", "サ変可能", ..] => "名詞,サ変接続",
        ["名詞", "普通名詞", "形状詞可能", ..] | ["形状詞", ..] => {
            "名詞,形容動詞語幹"
        }
        ["名詞", "数詞", ..] => "名詞,数",
        ["代名詞", ..] => "名詞,代名詞,一般",
        ["助動詞", ..] => "助動詞",
        ["名詞", "普通名詞", "副詞可能", ..] => "名詞,副詞可能",
        ["名詞", "固有名詞", "人名", "名", ..] => "名詞,固有名詞,人名,名",
        ["名詞", "固有名詞", "人名", "姓", ..] => "名詞,固有名詞,人名,姓",
        ["名詞", "固有名詞", "人名", ..] => "名詞,固有名詞,人名,一般",
        ["名詞", "固有名詞", "地名", ..] => "名詞,固有名詞,地域,一般",
        ["名詞", "固有名詞", ..] => "名詞,固有名詞,一般",
        ["接頭辞", ..] => "接頭詞",
        ["接尾辞", ..] => "名詞,接尾",
        [
            "動詞" | "形容詞" | "副詞" | "接続詞" | "連体詞" | "感動詞",
            ..,
        ] => p[0],
        _ => return default,
    };
    let class = p[4]
        .replace('-', "・")
        .replace("上一段", "一段")
        .replace("下一段", "一段");
    let class = class
        .strip_prefix("一段・")
        .map_or(class.as_str(), |_| "一段");
    let form = match p[5].split('-').next().unwrap() {
        "終止形" | "連体形" => "基本形",
        s => s,
    };
    let sub = match p[0] {
        "動詞" | "形容詞" if p[1] == "一般" => "自立",
        "接頭辞" => "名詞接続",
        _ => p[1],
    };
    features
        .iter()
        .enumerate()
        .filter(|(_, s)| s.strip_prefix(kind).is_some_and(|t| t.starts_with(',')))
        .max_by_key(|(i, s)| {
            let f: Vec<_> = s.split(',').collect();
            (
                kind == "助動詞" && s.as_str() == "助動詞,*,*,*,*,*,*",
                f.get(6).is_none_or(|v| *v == "*"),
                f.get(5) == Some(&form),
                f.get(4).is_some_and(|v| v.starts_with(class)),
                f.get(1) == Some(&sub),
                f.get(2) == Some(&"一般"),
                std::cmp::Reverse(*i),
            )
        })
        .map_or(default, |(i, _)| i as u16)
}

pub(crate) fn merge(
    dir: &Path,
    entries: &mut Vec<InputEntry>,
    features: &[String],
    default: u16,
) -> Result<(), DictError> {
    let mut paths = fs::read_dir(dir)?
        .map(|e| e.map(|x| x.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.retain(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|s| s.ends_with("_lex.csv"))
    });
    paths.sort_by_key(|p| {
        (
            match p.file_name().unwrap().to_str() {
                Some("small_lex.csv") => 0,
                Some("core_lex.csv") => 1,
                Some("notcore_lex.csv") => 2,
                _ => 3,
            },
            p.clone(),
        )
    });
    if paths.is_empty() {
        return Err(DictError::InvalidData("no Sudachi *_lex.csv files".into()));
    }
    let existing: HashSet<_> = entries
        .iter()
        .map(|e| (e.reading.as_str(), e.surface.as_str()))
        .collect();
    let mut cache = HashMap::new();
    let mut extra = HashMap::new();
    let mut fields = Vec::new();
    let mut line = String::new();
    for path in paths {
        let mut reader = BufReader::new(fs::File::open(path)?);
        while record(&mut reader, &mut line, &mut fields)? {
            if fields.len() < 12 || matches!(fields[5].as_str(), "補助記号" | "空白" | "記号")
            {
                continue;
            }
            let Ok(cost) = fields[3].parse::<i64>() else {
                continue;
            };
            // Auto-assigned rows often have zero cost. Apply the floor in Mozc
            // units before deduplicating them against explicitly priced rows.
            let floor = if fields[1] == "-1" { 9000 } else { 3800 };
            let cost = (cost.saturating_mul(45) / 100 + 4200).clamp(floor, 14500) as i16;
            let Some(kana) = reading(&decode(&fields[11])) else {
                continue;
            };
            // Column 0 is the normalized lookup key, column 4 the display form.
            let surface = decode(&fields[4]);
            if surface.is_empty() || existing.contains(&(kana.as_str(), surface.as_str())) {
                continue;
            }
            let key = fields[5..11].join(",");
            let id = *cache
                .entry(key)
                .or_insert_with_key(|k| pos(features, k, default));
            let value = extra.entry((kana, surface)).or_insert((cost, id));
            if cost < value.0 {
                *value = (cost, id)
            }
        }
    }
    drop(existing);
    let start = entries.len();
    entries.extend(
        extra
            .into_iter()
            .map(|((kana, surface), (cost, id))| InputEntry::new(kana, surface, id, id, cost)),
    );
    entries[start..]
        .sort_unstable_by(|a, b| (&a.reading, &a.surface).cmp(&(&b.reading, &b.surface)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pos_mapping() {
        let mappings = [
            ("名詞,普通名詞,一般,*,*,*", "名詞,一般,*,*,*,*,*"),
            (
                "名詞,普通名詞,形状詞可能,*,*,*",
                "名詞,形容動詞語幹,*,*,*,*,*",
            ),
            ("名詞,普通名詞,副詞可能,*,*,*", "名詞,副詞可能,*,*,*,*,*"),
            ("名詞,固有名詞,人名,名,*,*", "名詞,固有名詞,人名,名,*,*,*"),
            ("名詞,固有名詞,人名,姓,*,*", "名詞,固有名詞,人名,姓,*,*,*"),
            (
                "名詞,固有名詞,人名,一般,*,*",
                "名詞,固有名詞,人名,一般,*,*,*",
            ),
            (
                "名詞,固有名詞,地名,一般,*,*",
                "名詞,固有名詞,地域,一般,*,*,*",
            ),
            ("名詞,固有名詞,一般,*,*,*", "名詞,固有名詞,一般,*,*,*,*"),
            (
                "動詞,一般,*,*,五段-カ行,連用形-一般",
                "動詞,自立,*,*,五段・カ行イ音便,連用形,*",
            ),
            (
                "動詞,一般,*,*,五段-カ行,終止形-一般",
                "動詞,自立,*,*,五段・カ行イ音便,基本形,*",
            ),
        ];
        let features: Vec<_> = mappings
            .iter()
            .map(|(_, feature)| feature.to_string())
            .collect();
        for (id, (key, _)) in mappings.iter().enumerate() {
            assert_eq!(pos(&features, key, 0), id as u16);
        }
        assert_eq!(pos(&features, "副詞,*,*,*,*,*", 0), 0);
    }

    #[test]
    fn additional_pos_mapping() {
        let features = [
            "名詞,一般,*,*,*,*,*",
            "名詞,形容動詞語幹,*,*,*,*,*",
            "助動詞,*,*,*,特殊・ダ,基本形,*",
            "助動詞,*,*,*,*,*,*",
            "名詞,代名詞,一般,*,*,*,*",
            "名詞,数,*,*,*,*,*",
        ]
        .map(String::from);
        assert_eq!(pos(&features, "形状詞,一般,*,*,*,*", 0), 1);
        assert_eq!(pos(&features, "助動詞,*,*,*,助動詞-ダ,終止形-一般", 0), 3);
        assert_eq!(pos(&features, "代名詞,*,*,*,*,*", 0), 4);
        assert_eq!(pos(&features, "名詞,数詞,*,*,*,*", 0), 5);
    }

    #[test]
    fn merge_csv() {
        let dir = std::env::temp_dir().join(format!("sudachi-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("small_lex.csv"),
            r#"a,1,1,1234,"A\u002c""B",名詞,普通名詞,一般,*,*,*,エー
a,1,1,100,既存,名詞,普通名詞,一般,*,*,*,キソン
a,-1,1,0,100,名詞,数詞,*,*,*,*,ヒャク
a,-1,1,0,1000本,名詞,普通名詞,一般,*,*,*,センボン
a,-1,1,15000,高額,形状詞,一般,*,*,*,*,コウガク
a,-1,1,0,"A,""B",名詞,普通名詞,一般,*,*,*,エー
a,-1,1,0,記号,記号,*,*,*,*,*,キゴウ
a,-1,1,0,無効,名詞,普通名詞,一般,*,*,*,ム!コウ
a,-1,1,0,,名詞,普通名詞,一般,*,*,*,カラ
"#,
        )
        .unwrap();
        fs::write(
            dir.join("core_lex.csv"),
            "a,1,1,1000,\"A,\"\"B\",名詞,普通名詞,サ変可能,*,*,*,エー\r\n",
        )
        .unwrap();
        let mut entries = vec![InputEntry::new("きそん", "既存", 3, 4, 9000)];
        let mut expected = entries.clone();
        expected.push(InputEntry::new("えー", "A,\"B", 1, 1, 4650));
        expected.push(InputEntry::new("こうがく", "高額", 0, 0, 10950));
        expected.push(InputEntry::new("せんぼん", "1000本", 0, 0, 9000));
        expected.push(InputEntry::new("ひゃく", "100", 0, 0, 9000));
        merge(
            &dir,
            &mut entries,
            &[
                "名詞,一般,*,*,*,*,*".into(),
                "名詞,サ変接続,*,*,*,*,*".into(),
            ],
            0,
        )
        .unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(entries, expected);
        assert_eq!(reading("ヴウ\u{3099}ハ\u{309a}ヽヾ").unwrap(), "ゔゔぱゝゞ");
        assert_eq!(decode("\\u0028\\u007c\\u0029"), "(|)");
    }
}
