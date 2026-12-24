//! Dictionary compiler for Mozc, overlay and Sudachi sources.

use crate::{dict, kana};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

struct Word {
    key: Vec<u8>,
    surface: String,
    lid: u16,
    rid: u16,
    cost: i16,
}

/// Matcher for the POS patterns in Mozc's rule files.
struct Pattern {
    alts: Vec<String>,
    /// Trailing text after a match need not start a new field.
    open: bool,
}

impl Pattern {
    fn new(p: &str) -> Self {
        let open = p == "*" || p.ends_with(',');
        let end = if p.ends_with('$') { "$" } else { "" };
        let p = p.trim_start_matches('^').trim_end_matches('$');
        Self { alts: expand(p).into_iter().map(|a| a + end).collect(), open }
    }

    fn matches(&self, feature: &str) -> bool {
        self.alts.iter().any(|a| glob(a.as_bytes(), feature.as_bytes(), self.open))
    }
}

/// Expands `a(b|c)d` into its alternatives.
fn expand(p: &str) -> Vec<String> {
    let Some(open) = p.find('(') else { return vec![p.to_owned()] };
    let (mut depth, mut from, mut close, mut parts) = (0, open + 1, p.len(), vec![]);
    for (i, c) in p.char_indices().skip_while(|(i, _)| *i < open) {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '|' if depth == 1 => {
                parts.push(&p[from..i]);
                from = i + 1;
            }
            _ => {}
        }
        if depth == 0 {
            close = i;
            break;
        }
    }
    parts.push(&p[from..close]);
    let tails = expand(p.get(close + 1..).unwrap_or(""));
    let mut out = vec![];
    for x in parts.iter().flat_map(|x| expand(x)) {
        out.extend(tails.iter().map(|t| format!("{}{x}{t}", &p[..open])));
    }
    out
}

fn glob(p: &[u8], s: &[u8], open: bool) -> bool {
    match p.first() {
        None => open || s.is_empty() || s[0] == b',',
        Some(b'$') if p.len() == 1 => s.is_empty(),
        Some(b'*') => {
            let run = s.iter().position(|&c| c == b',').unwrap_or(s.len());
            (1..=run).any(|n| glob(&p[1..], &s[n..], open))
        }
        Some(c) => s.first() == Some(c) && glob(&p[1..], &s[1..], open),
    }
}

fn rules(path: &Path) -> io::Result<Vec<Vec<String>>> {
    Ok(fs::read_to_string(path)?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().map(str::to_owned).collect())
        .collect())
}

fn word(key: &str, surface: &str, lid: u16, rid: u16, cost: i32) -> Option<Word> {
    let key = kana::encode(key);
    let ok = !key.is_empty() && !key.contains(&0) && key.len() < 200 && !surface.is_empty() && surface.len() < 256;
    // The particle に must not turn into 2; digits stay available for picking.
    let digit = key.len() == 1 && key[0] <= 92 && surface.chars().all(|c| matches!(c, '0'..='9' | '０'..='９'));
    let cost = if digit { cost + 9000 } else { cost };
    ok.then(|| Word { key, surface: surface.into(), lid, rid, cost: cost.clamp(-32000, 32000) as i16 })
}

pub fn build(mozc: &Path, overlays: &[PathBuf], sudachi: Option<&Path>, out: &Path) -> io::Result<()> {
    let features: Vec<String> = fs::read_to_string(mozc.join("id.def"))?
        .lines()
        .filter_map(|l| l.split_once(' ').map(|x| x.1.to_owned()))
        .collect();
    let mut words = vec![];
    for i in 0..10 {
        for l in fs::read_to_string(mozc.join(format!("dictionary{i:02}.txt")))?.lines() {
            if let [k, l, r, c, s, ..] = l.split('\t').collect::<Vec<_>>()[..] {
                words.extend(word(k, s, l.parse().unwrap(), r.parse().unwrap(), c.parse().unwrap()));
            }
        }
    }
    let base = words.len();
    for o in overlays {
        // Emoji and symbols are for picking, never for automatic conversion.
        let picked = o.ends_with("symbols_emoji.tsv");
        for l in fs::read_to_string(o)?.lines() {
            if let [k, s, c, l, r, ..] = l.split('\t').collect::<Vec<_>>()[..]
                && let (Ok(c), Ok(l), Ok(r)) = (c.parse::<i32>(), l.parse(), r.parse()) {
                    let lift = picked && k.chars().any(|c| kana::is_kana(c) || c.is_ascii_alphanumeric());
                    words.extend(word(k, s, l, r, if lift { c + 6000 } else { c }));
                }
        }
    }
    let plain = words.len();
    if let Some(dir) = sudachi {
        sudachi_words(dir, &features, &mut words)?;
    }
    eprintln!("mozc {base}, overlays {}, sudachi {}", plain - base, words.len() - plain);
    // Keep the cheapest copy of each reading, surface and POS triple.
    words.sort_by(|a, b| {
        (&a.key, a.cost, &a.surface, a.lid, a.rid).cmp(&(&b.key, b.cost, &b.surface, b.lid, b.rid))
    });
    let mut seen = HashSet::new();
    let mut prev: Vec<u8> = vec![];
    words.retain(|w| {
        if w.key != prev {
            seen.clear();
            prev.clone_from(&w.key);
        }
        seen.insert((w.surface.clone(), w.lid, w.rid))
    });
    write(mozc, &features, &words, out)
}

fn le32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn le16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn boundaries(mozc: &Path, pos: usize, feature: impl Fn(usize) -> String) -> io::Result<Vec<u8>> {
    let mut set = vec![0u8; pos * pos];
    let ids = |p: &str| -> Vec<usize> {
        let m = Pattern::new(p);
        (0..pos).filter(|&i| p == "*" || m.matches(&feature(i))).collect()
    };
    for r in rules(&mozc.join("segmenter.def"))? {
        let (left, right) = (ids(&r[0]), ids(&r[1]));
        let v = if r[2] == "true" { 1 } else { 2 };
        for &a in &left {
            for &b in &right {
                if set[a * pos + b] == 0 {
                    set[a * pos + b] = v;
                }
            }
        }
    }
    let mut bound = vec![0u8; (pos * pos).div_ceil(8)];
    for i in 0..pos * pos {
        if set[i] != 2 || i < pos || i % pos == 0 {
            bound[i / 8] |= 1 << (i % 8);
        }
    }
    Ok(bound)
}

fn write(mozc: &Path, features: &[String], words: &[Word], out: &Path) -> io::Result<()> {
    let mut lines = BufReader::new(fs::File::open(mozc.join("connection_single_column.txt"))?).lines();
    let pos: usize = lines.next().unwrap()?.trim().parse().unwrap();
    let mut conn = vec![0u16; pos * pos + 1];
    for (i, l) in lines.enumerate().take(pos * pos) {
        conn[(i % pos) * pos + i / pos] = l?.trim().parse().unwrap();
    }
    let feature = |i: usize| features.get(i).cloned().unwrap_or_default();
    let mut edge = [vec![0u16; pos], vec![0u16; pos]];
    let costs: Vec<_> = rules(&mozc.join("boundary.def"))?
        .into_iter()
        .map(|r| ((r[0] == "SUFFIX") as usize, Pattern::new(&r[1]), r[2].parse::<u16>().unwrap()))
        .collect();
    for (side, table) in edge.iter_mut().enumerate() {
        for (i, c) in table.iter_mut().enumerate() {
            *c = costs.iter().find(|r| r.0 == side && r.1.matches(&feature(i))).map_or(0, |r| r.2);
        }
    }
    let bound = boundaries(mozc, pos, feature)?;

    let (mut bucket, mut key_off, mut keys) = (vec![0u32; 65537], vec![0u32], vec![]);
    let (mut ent_off, mut ents, mut pool) = (vec![], vec![], Vec::<u8>::new());
    let mut dedup: HashMap<&str, u32> = HashMap::new();
    let mut latin: BTreeMap<String, (i16, &str)> = BTreeMap::new();
    for (i, w) in words.iter().enumerate() {
        if i == 0 || words[i - 1].key != w.key {
            keys.extend(&w.key);
            key_off.push(keys.len() as u32);
            ent_off.push(i as u32);
            bucket[((w.key[0] as usize) << 8 | w.key.get(1).copied().unwrap_or(0) as usize) + 1] += 1;
        }
        let surf = *dedup.entry(&w.surface).or_insert_with(|| {
            pool.extend(w.surface.as_bytes());
            (pool.len() - w.surface.len()) as u32
        });
        ents.extend(surf.to_le_bytes());
        ents.extend(w.lid.to_le_bytes());
        ents.extend(w.rid.to_le_bytes());
        ents.extend(w.cost.to_le_bytes());
        ents.extend([w.surface.len() as u8, 0]);
        let s = w.surface.as_str();
        if s.len() >= 2 && s.as_bytes()[0].is_ascii_alphabetic() && s.bytes().all(|c| c.is_ascii_alphanumeric()) {
            let e = latin.entry(s.to_ascii_lowercase()).or_insert((i16::MAX, s));
            if w.cost < e.0 {
                *e = (w.cost, s);
            }
        }
    }
    let n = ent_off.len() as u32;
    ent_off.push(words.len() as u32);
    for i in 1..bucket.len() {
        bucket[i] += bucket[i - 1];
    }
    let (mut latin_off, mut latin_pool) = (vec![0u32], vec![]);
    for (_, s) in latin.values() {
        latin_pool.extend(s.as_bytes());
        latin_off.push(latin_pool.len() as u32);
    }

    let sections = [
        le32(&bucket),
        le32(&key_off),
        keys,
        le32(&ent_off),
        ents,
        pool,
        le16(&conn),
        le16(&edge[0]),
        le16(&edge[1]),
        bound,
        le32(&latin_off),
        latin_pool,
    ];
    let mut head = dict::MAGIC.to_vec();
    for v in [n, words.len() as u32, pos as u32, latin.len() as u32] {
        head.extend(v.to_le_bytes());
    }
    let mut at = dict::HEADER;
    for s in &sections {
        head.extend((at as u32 / 16).to_le_bytes());
        at += s.len().next_multiple_of(16);
    }
    head.extend((at as u32 / 16).to_le_bytes());
    for name in ["名詞,一般,", "名詞,固有名詞,一般,", "名詞,数,アラビア数字,"] {
        let id = features.iter().position(|f| f.starts_with(name)).expect("known POS");
        head.extend((id as u32).to_le_bytes());
    }
    head.resize(dict::HEADER, 0);
    let tmp = out.with_extension("tmp");
    let mut f = io::BufWriter::new(fs::File::create(&tmp)?);
    f.write_all(&head)?;
    for s in &sections {
        f.write_all(s)?;
        f.write_all(&[0; 16][..s.len().next_multiple_of(16) - s.len()])?;
    }
    f.into_inner()?.sync_all()?;
    fs::rename(&tmp, out)?;
    eprintln!("{n} readings, {} entries, {} English words, {} MiB", words.len(), latin.len(), at >> 20);
    Ok(())
}

fn csv(l: &str) -> Vec<String> {
    let (mut out, mut cur, mut quoted) = (vec![], String::new(), false);
    let mut it = l.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            '"' if quoted || cur.is_empty() => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn unescape(s: &str) -> String {
    let (mut out, mut rest) = (String::new(), s);
    while let Some((head, tail)) = rest.split_once("\\u") {
        out.push_str(head);
        match tail.get(..4).and_then(|h| u32::from_str_radix(h, 16).ok()).and_then(char::from_u32) {
            Some(c) => {
                out.push(c);
                rest = &tail[4..];
            }
            None => {
                out.push_str("\\u");
                rest = tail;
            }
        }
    }
    out + rest
}

fn sudachi_words(dir: &Path, features: &[String], words: &mut Vec<Word>) -> io::Result<()> {
    let known: HashSet<(Vec<u8>, String)> = words.iter().map(|w| (w.key.clone(), w.surface.clone())).collect();
    let general = features.iter().position(|f| f.starts_with("名詞,一般")).unwrap() as u16;
    let mut ids: HashMap<String, u16> = HashMap::new();
    let mut extra: HashMap<(Vec<u8>, String), (i32, u16)> = HashMap::new();
    for name in ["small_lex.csv", "core_lex.csv", "notcore_lex.csv"] {
        let path = dir.join(name);
        if !path.exists() {
            continue;
        }
        for l in BufReader::new(fs::File::open(path)?).lines() {
            let f = csv(&l?);
            if f.len() < 12 || matches!(f[5].as_str(), "補助記号" | "空白" | "記号") {
                continue;
            }
            let Ok(c) = f[3].parse::<i32>() else { continue };
            // Sudachi costs map onto Mozc's scale; unpriced rows get a high floor.
            let floor = if f[1] == "-1" { 9000 } else { 3800 };
            let cost = (c.saturating_mul(45) / 100 + 4200).clamp(floor, 14500);
            let surface = unescape(&f[4]);
            let Some(w) = word(&kana::hira(&unescape(&f[11])), &surface, 0, 0, cost) else { continue };
            if w.key.iter().any(|&k| k > 92) || known.contains(&(w.key.clone(), surface.clone())) {
                continue;
            }
            let id = *ids.entry(f[5..11].join(",")).or_insert_with_key(|k| pos_id(features, k).unwrap_or(general));
            let e = extra.entry((w.key, surface)).or_insert((cost, id));
            if cost < e.0 {
                *e = (cost, id);
            }
        }
    }
    words.extend(extra.into_iter().map(|((key, surface), (c, id))| Word {
        key,
        surface,
        lid: id,
        rid: id,
        cost: c as i16,
    }));
    Ok(())
}

fn pos_id(features: &[String], pos: &str) -> Option<u16> {
    let p: Vec<_> = pos.split(',').collect();
    let kind = match p[..] {
        ["名詞", "普通名詞", "サ変可能", ..] => "名詞,サ変接続",
        ["名詞", "普通名詞", "形状詞可能", ..] | ["形状詞", ..] => "名詞,形容動詞語幹",
        ["名詞", "普通名詞", "副詞可能", ..] => "名詞,副詞可能",
        ["名詞", "数詞", ..] => "名詞,数",
        ["代名詞", ..] => "名詞,代名詞,一般",
        ["名詞", "固有名詞", "人名", "名", ..] => "名詞,固有名詞,人名,名",
        ["名詞", "固有名詞", "人名", "姓", ..] => "名詞,固有名詞,人名,姓",
        ["名詞", "固有名詞", "人名", ..] => "名詞,固有名詞,人名,一般",
        ["名詞", "固有名詞", "地名", ..] => "名詞,固有名詞,地域,一般",
        ["名詞", "固有名詞", ..] => "名詞,固有名詞,一般",
        ["接頭辞", ..] => "接頭詞,名詞接続",
        ["接尾辞", ..] => "名詞,接尾",
        ["助動詞" | "動詞" | "形容詞" | "副詞" | "接続詞" | "連体詞" | "感動詞", ..] => p[0],
        _ => return None,
    };
    let class = p[4].replace('-', "・").replace("上一段", "一段").replace("下一段", "一段");
    let class = if class.starts_with("一段") { "一段" } else { &class };
    let form = match p[5].split('-').next().unwrap() {
        "終止形" | "連体形" => "基本形",
        f => f,
    };
    features
        .iter()
        .enumerate()
        .filter(|(_, f)| f.strip_prefix(kind).is_some_and(|t| t.starts_with(',')))
        .max_by_key(|(i, f)| {
            let f: Vec<_> = f.split(',').collect();
            (
                f.get(6).is_none_or(|w| *w == "*"),
                f.get(5) == Some(&form),
                f.get(4).is_some_and(|c| c.starts_with(class)),
                f.get(1) == Some(&"自立") || f.get(2) == Some(&"一般"),
                std::cmp::Reverse(*i),
            )
        })
        .map(|(i, _)| i as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        let m = |p: &str, f: &str| Pattern::new(p).matches(f);
        assert!(m("^助詞,接続助詞", "助詞,接続助詞,*,*,*,*,て"));
        assert!(!m("^助詞,接続", "助詞,接続助詞,*,*,*,*,て"));
        assert!(m("記号,(句点|読点)", "記号,読点,*,*,*,*,*"));
        assert!(m("^助詞,*,*,*,*,*,(ヲ|ニ)$", "助詞,格助詞,一般,*,*,*,ニ"));
        assert!(m("名詞,接尾,", "名詞,接尾,一般,*"));
        assert_eq!(expand("a(b|c(d|e))f"), ["abf", "acdf", "acef"]);
    }

    #[test]
    fn quoted_csv() {
        assert_eq!(csv("a,\"b,\"\"c\",d"), ["a", "b,\"c", "d"]);
        assert_eq!(unescape("A\\u002cB"), "A,B");
    }
}
