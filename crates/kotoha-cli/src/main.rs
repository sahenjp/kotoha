use std::error::Error;
use std::io::{BufRead, BufWriter, Write, stdin, stdout};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use kotoha_core::{
    ConvertOptions, HistoryBoosts, Lattice, Lexicon, LiveSession, kata_to_hira, segment_path,
};
use kotoha_dict::{CompiledDict, compile_mozc_dir};
use serde::{Deserialize, Serialize};

struct DictLexicon<'a>(&'a CompiledDict);

impl Lexicon for DictLexicon<'_> {
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, kotoha_core::EntryRef<'a>),
    {
        self.0.for_each_prefix_match(reading, |len, entry| {
            f(
                len,
                kotoha_core::EntryRef {
                    surface: entry.surface,
                    lid: entry.lid,
                    rid: entry.rid,
                    cost: entry.cost,
                },
            );
        });
    }

    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        self.0.connection_cost(left_rid, right_lid)
    }

    fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.0.boundary_prefix_cost(lid)
    }

    fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.0.boundary_suffix_cost(rid)
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        self.0.is_segment_boundary(left_rid, right_lid)
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "kotoha-cli",
    version,
    about = "Kotoha Rust-Mozc conversion CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Compile a Mozc OSS dictionary directory into a zero-copy .kdict file.
    Compile {
        #[arg(long)]
        mozc_dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        overlay: Vec<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Convert a reading once, or serve newline-delimited JSON requests.
    Convert {
        #[arg(long)]
        dict: PathBuf,
        #[arg(long, default_value_t = 1)]
        nbest: usize,
        #[arg(long)]
        jsonl: bool,
        #[arg(long)]
        prefix: Option<String>,
        #[arg(long)]
        use_history: bool,
        /// Negative per-entry cost adjustment applied to exact history pairs.
        #[arg(long, default_value_t = -500, allow_negative_numbers = true)]
        history_boost: i32,
        #[arg(value_name = "READING")]
        reading: Option<String>,
    },
    /// Demonstrate per-keystroke live conversion for a romaji input.
    Live {
        #[arg(long)]
        dict: PathBuf,
        #[arg(value_name = "ROMAJI")]
        romaji: String,
    },
}

#[derive(Debug, Serialize)]
struct CompileReport {
    entry_count: usize,
    unique_readings: usize,
    pos_size: usize,
    trie_nodes: usize,
    file_bytes: usize,
    elapsed_ms: u128,
}

#[derive(Debug, Deserialize)]
struct JsonlRequest {
    input: String,
    #[serde(default)]
    #[allow(dead_code)]
    context: String,
    #[serde(default)]
    history: Vec<HistoryPair>,
    #[serde(default)]
    #[allow(dead_code)]
    app_domain: String,
}

#[derive(Debug, Deserialize)]
struct HistoryPair {
    reading: String,
    surface: String,
}

#[derive(Debug, Serialize)]
struct JsonlResponse {
    output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Commands::Compile {
            mozc_dir,
            out,
            overlay,
            json,
        } => compile_command(&mozc_dir, &out, &overlay, json),
        Commands::Convert {
            dict,
            nbest,
            jsonl,
            prefix,
            use_history,
            history_boost,
            reading,
        } => convert_command(
            &dict,
            nbest,
            jsonl,
            prefix.as_deref(),
            use_history,
            history_boost,
            reading.as_deref(),
        ),
        Commands::Live { dict, romaji } => live_command(&dict, &romaji),
    }
}

fn compile_command(
    mozc_dir: &Path,
    out: &Path,
    overlays: &[PathBuf],
    json: bool,
) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let overlay_refs: Vec<_> = overlays.iter().map(PathBuf::as_path).collect();
    let stats = compile_mozc_dir(mozc_dir, out, &overlay_refs)?;
    let report = CompileReport {
        entry_count: stats.entry_count,
        unique_readings: stats.unique_readings,
        pos_size: stats.pos_size,
        trie_nodes: stats.trie_nodes,
        file_bytes: stats.file_bytes,
        elapsed_ms: started.elapsed().as_millis(),
    };
    if json {
        println!("{}", serde_json::to_string(&report)?);
    } else {
        println!(
            "entry_count={} unique_readings={} pos_size={} trie_nodes={} file_bytes={} elapsed_ms={}",
            report.entry_count,
            report.unique_readings,
            report.pos_size,
            report.trie_nodes,
            report.file_bytes,
            report.elapsed_ms
        );
    }
    Ok(())
}

fn normalize_reading(input: &str) -> String {
    kata_to_hira(input)
}

fn make_boosts(pairs: &[HistoryPair], boost: i32) -> HistoryBoosts {
    pairs
        .iter()
        .filter(|pair| !pair.reading.is_empty() && !pair.surface.is_empty())
        .map(|pair| {
            (
                (normalize_reading(&pair.reading), pair.surface.clone()),
                boost,
            )
        })
        .collect()
}

fn convert_paths(
    lexicon: &dyn Lexicon,
    input: &str,
    nbest: usize,
    prefix: Option<&str>,
    history_boosts: Option<&HistoryBoosts>,
) -> Vec<kotoha_core::LatticePath> {
    let normalized = normalize_reading(input);
    Lattice::new().convert_nbest(
        lexicon,
        &normalized,
        nbest,
        ConvertOptions {
            prefix_constraint: prefix,
            history_boosts,
            max_nbest: nbest.max(1),
            ..ConvertOptions::default()
        },
    )
}

fn convert_command(
    dict_path: &Path,
    nbest: usize,
    jsonl: bool,
    prefix: Option<&str>,
    use_history: bool,
    history_boost: i32,
    reading: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let dict = CompiledDict::open(dict_path)?;
    let lexicon = DictLexicon(&dict);
    if jsonl {
        return convert_jsonl(&lexicon, nbest, prefix, use_history, history_boost);
    }

    let reading = reading.ok_or("convert requires READING unless --jsonl is used")?;
    let paths = convert_paths(&lexicon, reading, nbest, prefix, None);
    if nbest <= 1 {
        println!("{}", paths.first().map_or("", |path| path.surface.as_str()));
    } else {
        let normalized = normalize_reading(reading);
        for (rank, path) in paths.iter().enumerate() {
            let segments = segment_path(&lexicon, &normalized, path, &[])
                .into_iter()
                .map(|segment| segment.surface)
                .collect::<Vec<_>>()
                .join("|");
            println!(
                "{}\t{}\tcost={}\tsegments={}",
                rank + 1,
                path.surface,
                path.total_cost,
                segments
            );
        }
    }
    Ok(())
}

fn convert_jsonl(
    lexicon: &DictLexicon<'_>,
    nbest: usize,
    prefix: Option<&str>,
    use_history: bool,
    history_boost: i32,
) -> Result<(), Box<dyn Error>> {
    let stdin = stdin();
    let stdout = stdout();
    let mut input = stdin.lock();
    let mut output = BufWriter::new(stdout.lock());
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            output.flush()?;
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        let response_text = match serde_json::from_str::<JsonlRequest>(&line) {
            Ok(request) => {
                let boosts = use_history.then(|| make_boosts(&request.history, history_boost));
                let paths = convert_paths(lexicon, &request.input, nbest, prefix, boosts.as_ref());
                let text = paths
                    .first()
                    .map_or_else(String::new, |path| path.surface.clone());
                serde_json::to_string(&JsonlResponse {
                    output: text,
                    error: None,
                })?
            }
            Err(error) => serde_json::to_string(&JsonlResponse {
                output: String::new(),
                error: Some(error.to_string()),
            })?,
        };
        output.write_all(response_text.as_bytes())?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
}

fn live_command(dict_path: &Path, romaji: &str) -> Result<(), Box<dyn Error>> {
    let dict = CompiledDict::open(dict_path)?;
    let lexicon = DictLexicon(&dict);
    let mut session = LiveSession::new();
    for ch in romaji.chars() {
        let started = Instant::now();
        let view = session.push_ascii(ch, &lexicon);
        let elapsed_us = started.elapsed().as_micros();
        let segments = view
            .segments
            .iter()
            .map(|segment| segment.surface.as_str())
            .collect::<Vec<_>>()
            .join("|");
        println!(
            "{}\treading={}\tdisplay={}\tsegments={}\telapsed_us={}",
            ch.escape_default(),
            view.reading,
            view.display_text,
            segments,
            elapsed_us
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn katakana_normalization_preserves_choonpu_punctuation_ascii_kanji_and_digits() {
        assert_eq!(
            normalize_reading("セイネンシデカクコトノリユウトシテ、ABC漢字１２3ー"),
            "せいねんしでかくことのりゆうとして、ABC漢字１２3ー"
        );
    }

    #[test]
    fn history_boosts_normalize_katakana_readings() {
        let pairs = vec![HistoryPair {
            reading: "キョウ".to_owned(),
            surface: "今日".to_owned(),
        }];
        let boosts = make_boosts(&pairs, -500);
        assert_eq!(
            boosts.get(&("きょう".to_owned(), "今日".to_owned())),
            Some(&-500)
        );
    }
}
