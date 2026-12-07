mod hybrid;

use std::error::Error;
use std::io::{BufRead, BufWriter, Write, stdin, stdout};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use hybrid::{ContextHints, HistoryPair, VerifiedSpan};
use kotoha_core::{
    ConvertOptions, HistoryBoosts, Lattice, Lexicon, LatticePath, LiveSession, kata_to_hira,
    segment_path,
};
use kotoha_dict::{CompiledDict, compile_mozc_dir};
use kotoha_neural::{
    LatticeRescorer, LlamaEngine, LlamaEngineConfig, PromptFormat, SpeculativeConverter,
};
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

/// Conversion stage of the hybrid pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ConvertMode {
    /// Rust-Mozc lattice only.
    Lattice,
    /// Lattice draft, `libllama` speculative verification.
    Speculative,
    /// Lattice n-best rescored by `libllama`.
    Rescore,
}

impl ConvertMode {
    fn is_neural(self) -> bool {
        !matches!(self, Self::Lattice)
    }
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
        /// GGUF model for the neural stage; omit for pure Rust-Mozc conversion.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Conversion stage; defaults to `speculative` with `--model`, else `lattice`.
        #[arg(long, value_enum)]
        mode: Option<ConvertMode>,
        /// Layers offloaded to the GPU for the neural stage.
        #[arg(long, default_value_t = 99, allow_negative_numbers = true)]
        ngl: i32,
        /// CPU threads used by the neural stage.
        #[arg(long, default_value_t = 4)]
        threads: i32,
        /// Rounds of speculative verification per conversion.
        #[arg(long, default_value_t = 4)]
        max_rounds: usize,
        /// Lattice candidates rescored by the neural stage in `rescore` mode.
        #[arg(long, default_value_t = 12)]
        top_k: usize,
        /// Fuse the multi-tier context engine (history, interference guard, app domain).
        #[arg(long)]
        use_context: bool,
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
    context: String,
    #[serde(default)]
    history: Vec<HistoryPair>,
    #[serde(default)]
    app_domain: String,
}

#[derive(Debug, Serialize)]
struct JsonlResponse {
    output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// One conversion request: the reading plus everything the context tiers need.
struct ConversionRequest<'a> {
    reading: &'a str,
    context: &'a str,
    history: &'a [HistoryPair],
    app_domain: &'a str,
}

#[derive(Debug, Clone)]
struct PipelineOptions {
    mode: ConvertMode,
    nbest: usize,
    prefix: Option<String>,
    use_history: bool,
    history_boost: i32,
    use_context: bool,
    ngl: i32,
    threads: i32,
    max_rounds: usize,
    top_k: usize,
    model: Option<PathBuf>,
}

/// The hybrid pipeline: context tiers -> lattice draft -> neural verification.
struct Pipeline<'a> {
    lexicon: &'a dyn Lexicon,
    options: PipelineOptions,
    engine: Option<LlamaEngine>,
}

impl<'a> Pipeline<'a> {
    fn new(lexicon: &'a dyn Lexicon, options: PipelineOptions) -> Result<Self, Box<dyn Error>> {
        let engine = if options.mode.is_neural() {
            let model = options
                .model
                .clone()
                .ok_or("--mode speculative/rescore requires --model")?;
            Some(LlamaEngine::new(LlamaEngineConfig {
                model_path: model,
                n_ctx: 2048,
                n_gpu_layers: options.ngl,
                n_threads: options.threads,
                add_special: false,
                parse_special: true,
            })?)
        } else {
            None
        };
        Ok(Self {
            lexicon,
            options,
            engine,
        })
    }

    fn mode(&self) -> ConvertMode {
        self.options.mode
    }

    fn lexicon(&self) -> &dyn Lexicon {
        self.lexicon
    }

    /// Resolves the context tiers, or `None` without `--use-context`.
    fn hints(&self, request: &ConversionRequest<'_>) -> Result<Option<ContextHints>, Box<dyn Error>> {
        if !self.options.use_context {
            return Ok(None);
        }
        Ok(Some(ContextHints::resolve(
            request.reading,
            request.context,
            request.app_domain,
            request.history,
        )?))
    }

    /// Merges `--use-history` boosts with the accepted history boosts.
    fn boosts(
        &self,
        request: &ConversionRequest<'_>,
        hints: Option<&ContextHints>,
    ) -> Option<HistoryBoosts> {
        let mut boosts =
            self.options
                .use_history
                .then(|| make_boosts(request.history, self.options.history_boost));
        if let Some(hints) = hints.filter(|hints| !hints.history_boosts.is_empty()) {
            boosts
                .get_or_insert_with(HistoryBoosts::new)
                .extend(hints.history_boosts.iter().map(|(key, boost)| (key.clone(), *boost)));
        }
        boosts
    }

    /// Lattice paths with the context tiers applied.
    fn lattice_paths(
        &self,
        request: &ConversionRequest<'_>,
        nbest: usize,
    ) -> Result<Vec<LatticePath>, Box<dyn Error>> {
        let hints = self.hints(request)?;
        let boosts = self.boosts(request, hints.as_ref());
        let dynamic_entries = hints
            .as_ref()
            .map_or_else(Vec::new, |hints| hints.dynamic_entries.clone());
        let normalized = normalize_reading(request.reading);
        if normalized.is_empty() {
            return Ok(Vec::new());
        }
        Ok(Lattice::new().convert_nbest(
            self.lexicon,
            &normalized,
            nbest,
            ConvertOptions {
                prefix_constraint: self.options.prefix.as_deref(),
                history_boosts: boosts.as_ref(),
                dynamic_entries,
                max_nbest: nbest.max(1),
                ..ConvertOptions::default()
            },
        ))
    }

    /// Converts one request and returns the single best surface.
    fn convert(&mut self, request: &ConversionRequest<'_>) -> Result<String, Box<dyn Error>> {
        let normalized = normalize_reading(request.reading);
        if normalized.is_empty() {
            return Ok(String::new());
        }
        if self.options.mode == ConvertMode::Lattice {
            return Ok(self
                .lattice_paths(request, 1)?
                .first()
                .map_or_else(String::new, |path| path.surface.clone()));
        }

        let hints = self.hints(request)?;
        let spans = hints.as_ref().map_or(&[][..], |hints| hints.spans.as_slice());
        let lexicon = self.lexicon;
        let engine = self
            .engine
            .as_mut()
            .ok_or("speculative/rescore mode requires --model")?;
        match self.options.mode {
            ConvertMode::Lattice => unreachable!("lattice mode already converted"),
            ConvertMode::Speculative => {
                let mut converter =
                    SpeculativeConverter::new(engine, lexicon, PromptFormat::ZenzV3)
                        .with_max_rounds(self.options.max_rounds);
                convert_with_spans(&normalized, request.context, spans, |reading, context| {
                    Ok(converter.convert(reading, context)?.surface)
                })
            }
            ConvertMode::Rescore => {
                let mut rescorer = LatticeRescorer::new(engine, lexicon, PromptFormat::ZenzV3);
                convert_with_spans(&normalized, request.context, spans, |reading, context| {
                    let result = rescorer.rescore(reading, context, self.options.top_k)?;
                    Ok(result
                        .candidates
                        .into_iter()
                        .next()
                        .map_or_else(String::new, |candidate| candidate.surface))
                })
            }
        }
    }
}

/// Uses the committed surfaces verbatim and sends the intervening segments to
/// the model with the caller's context and the conversion emitted so far.
fn convert_with_spans(
    reading: &str,
    context: &str,
    spans: &[VerifiedSpan],
    mut convert_segment: impl FnMut(&str, &str) -> Result<String, Box<dyn Error>>,
) -> Result<String, Box<dyn Error>> {
    if spans.is_empty() {
        return convert_segment(reading, context);
    }

    let mut output = String::new();
    let mut cursor = 0;
    for span in spans {
        let segment = &reading[cursor..span.start];
        if !segment.is_empty() {
            let left_context = composed_left_context(context, &output);
            output.push_str(&convert_segment(segment, &left_context)?);
        }
        output.push_str(&span.surface);
        cursor = span.end;
    }
    if cursor < reading.len() {
        let left_context = composed_left_context(context, &output);
        output.push_str(&convert_segment(&reading[cursor..], &left_context)?);
    }
    Ok(output)
}

/// Left context for a segment: the caller's text plus what was just produced.
fn composed_left_context(context: &str, emitted: &str) -> String {
    if emitted.is_empty() {
        context.to_owned()
    } else {
        format!("{context}{emitted}")
    }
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
            model,
            mode,
            ngl,
            threads,
            max_rounds,
            top_k,
            use_context,
            reading,
        } => {
            let mode = mode.unwrap_or(if model.is_some() {
                ConvertMode::Speculative
            } else {
                ConvertMode::Lattice
            });
            convert_command(
                &dict,
                PipelineOptions {
                    mode,
                    nbest,
                    prefix,
                    use_history,
                    history_boost,
                    use_context,
                    ngl,
                    threads,
                    max_rounds,
                    top_k,
                    model,
                },
                jsonl,
                reading.as_deref(),
            )
        }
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

fn convert_command(
    dict_path: &Path,
    options: PipelineOptions,
    jsonl: bool,
    reading: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let dict = CompiledDict::open(dict_path)?;
    let lexicon = DictLexicon(&dict);
    let nbest = options.nbest;
    let mut pipeline = Pipeline::new(&lexicon, options)?;
    if jsonl {
        return convert_jsonl(&mut pipeline);
    }

    let reading = reading.ok_or("convert requires READING unless --jsonl is used")?;
    let request = ConversionRequest {
        reading,
        context: "",
        history: &[],
        app_domain: "",
    };
    if pipeline.mode() == ConvertMode::Lattice && nbest > 1 {
        let normalized = normalize_reading(reading);
        let paths = pipeline.lattice_paths(&request, nbest)?;
        for (rank, path) in paths.iter().enumerate() {
            let segments = segment_path(pipeline.lexicon(), &normalized, path, &[])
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
        return Ok(());
    }
    println!("{}", pipeline.convert(&request)?);
    Ok(())
}

fn convert_jsonl(pipeline: &mut Pipeline<'_>) -> Result<(), Box<dyn Error>> {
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
                let conversion = pipeline.convert(&ConversionRequest {
                    reading: &request.input,
                    context: &request.context,
                    history: &request.history,
                    app_domain: &request.app_domain,
                });
                match conversion {
                    Ok(text) => serde_json::to_string(&JsonlResponse {
                        output: text,
                        error: None,
                    })?,
                    Err(error) => serde_json::to_string(&JsonlResponse {
                        output: String::new(),
                        error: Some(error.to_string()),
                    })?,
                }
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

    #[test]
    fn composed_left_context_appends_emitted_text_only_when_present() {
        assert_eq!(composed_left_context("お世話になった", ""), "お世話になった");
        assert_eq!(
            composed_left_context("お世話になった", "佳苗"),
            "お世話になった佳苗"
        );
        assert_eq!(composed_left_context("", "佳苗"), "佳苗");
    }

    #[test]
    fn neural_conversion_preserves_every_accepted_history_occurrence() {
        let reading = "かなえさん、かなえさん";
        let history = [HistoryPair {
            reading: "かなえ".to_owned(),
            surface: "佳苗".to_owned(),
        }];
        let hints = ContextHints::resolve(reading, "", "generic", &history).expect("resolve");
        let mut segments = Vec::new();
        let output = convert_with_spans(reading, "", &hints.spans, |segment, context| {
            segments.push((segment.to_owned(), context.to_owned()));
            Ok(segment.to_owned())
        })
        .expect("convert");
        assert_eq!(output, "佳苗さん、佳苗さん");
        assert_eq!(
            segments,
            [
                ("さん、".to_owned(), "佳苗".to_owned()),
                ("さん".to_owned(), "佳苗さん、佳苗".to_owned()),
            ]
        );
    }

    #[test]
    fn default_mode_follows_the_model_flag() {
        let assert_mode = |model: Option<PathBuf>, mode: Option<ConvertMode>, expected| {
            let resolved = mode.unwrap_or(if model.is_some() {
                ConvertMode::Speculative
            } else {
                ConvertMode::Lattice
            });
            assert_eq!(resolved, expected);
        };
        assert_mode(None, None, ConvertMode::Lattice);
        assert_mode(
            Some(PathBuf::from("model.gguf")),
            None,
            ConvertMode::Speculative,
        );
        assert_mode(None, Some(ConvertMode::Rescore), ConvertMode::Rescore);
    }

    #[test]
    fn only_lattice_mode_skips_the_neural_engine() {
        assert!(!ConvertMode::Lattice.is_neural());
        assert!(ConvertMode::Speculative.is_neural());
        assert!(ConvertMode::Rescore.is_neural());
    }
}
