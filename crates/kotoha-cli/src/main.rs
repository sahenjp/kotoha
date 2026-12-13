mod dag;
mod hybrid;
mod mozkey;

use std::error::Error;
use std::io::{BufRead, BufWriter, Write, stdin, stdout};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
#[cfg(feature = "neural")]
use hybrid::VerifiedSpan;
use hybrid::{ContextHints, HistoryPair};
use kotoha_config::{CompositionStyle, KotohaConfig};
use kotoha_context::{ContextManager, SpecialDictOptions, UserDict, UserDictEntry};
use kotoha_core::{
    ConvertOptions, HistoryBoosts, Lattice, LatticePath, Lexicon, LiveSession, kata_to_hira,
    segment_path,
};
use kotoha_dict::{CompiledDict, compile_mozc_and_sudachi_dir, compile_mozc_dir};
#[cfg(feature = "neural")]
use kotoha_neural::{
    AnyNeuralEngine, HybridConverter as NeuralHybridConverter, LatticeRescorer, LlamaEngineConfig,
    PromptFormat, PromptInput, SpeculativeConverter,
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
    /// One-pass verification of lattice top-1, with lattice rescoring only if ambiguous.
    Hybrid,
}

impl ConvertMode {
    fn is_neural(self) -> bool {
        !matches!(self, Self::Lattice)
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PromptFormatArg {
    Auto,
    ZenzV3,
    KotohaV1,
    KotohaZenz,
}

impl PromptFormatArg {
    #[cfg(feature = "neural")]
    fn resolve(self, model: Option<&Path>) -> PromptFormat {
        match self {
            Self::Auto => model.map_or(PromptFormat::default(), PromptFormat::detect_from_path),
            Self::ZenzV3 => PromptFormat::ZenzV3,
            Self::KotohaZenz => PromptFormat::KotohaZenz,
            Self::KotohaV1 => PromptFormat::KotohaV1,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ConfigPreset {
    Live,
    Mozc,
    Mozkey,
}

#[derive(Debug, Subcommand)]
enum ConfigCommands {
    /// Print the resolved config.json path.
    Path,
    /// Print the effective configuration as pretty JSON.
    Show,
    /// Print one configuration key.
    Get { key: String },
    /// Set one configuration key and save config.json.
    Set { key: String, value: String },
    /// Reset config.json to the complete documented defaults.
    Reset,
    /// Apply an interactive conversion preset without touching dictionary paths.
    Preset { preset: ConfigPreset },
}

#[derive(Debug, Subcommand)]
enum UserDictCommands {
    /// Print entries as JSON.
    List,
    /// Add or replace one entry.
    Add {
        reading: String,
        surface: String,
        #[arg(long)]
        pos: Option<String>,
        #[arg(long)]
        comment: Option<String>,
    },
    /// Remove one exact reading/surface pair.
    Remove { reading: String, surface: String },
    /// Import a Mozc user-dictionary TSV file.
    ImportMozc { input: PathBuf },
    /// Import accepted entries from a Mozkey history TSV file.
    ImportMozkey { input: PathBuf },
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect or edit the shared Kotoha configuration.
    Config {
        #[command(subcommand)]
        command: ConfigCommands,
    },
    /// Compile a Mozc OSS dictionary directory into a zero-copy .kdict file.
    Compile {
        #[arg(long)]
        mozc_dir: PathBuf,
        #[arg(long)]
        sudachi_dir: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        overlay: Vec<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Export a lattice, or check exact surface reachability with --target.
    Dag(dag::Args),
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
        /// GGUF model. Kotoha-Lite and Standard use native lattice decoding.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Neural prompt format. Auto infers it from the model filename.
        #[arg(long, value_enum, default_value = "auto")]
        prompt_format: PromptFormatArg,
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
        /// Experimentally rank near-tie neural continuations and the Mozc draft with EOS.
        #[arg(long)]
        search_alternatives: bool,
        /// Lattice candidates rescored by the neural stage in `rescore`/`hybrid` mode.
        #[arg(long, default_value_t = 12)]
        top_k: usize,
        /// Weight subtracted against scaled lattice cost in `rescore`/`hybrid` mode.
        /// Defaults to 0.0 for `rescore` compatibility and 0.35 for `hybrid`.
        #[arg(long, allow_negative_numbers = true, value_parser = parse_lattice_weight)]
        lattice_weight: Option<f32>,
        /// Enable context history, user dictionaries, and optional conversion dictionaries.
        #[arg(long)]
        use_context: bool,
        #[arg(value_name = "READING")]
        reading: Option<String>,
    },
    /// Import accepted Mozkey history from a TSV file.
    ImportMozkey {
        #[arg(long)]
        input: PathBuf,
        /// History database path; defaults to the resolved Kotoha history path.
        #[arg(long)]
        history_db: Option<PathBuf>,
    },
    /// Inspect and edit the personal user dictionary.
    UserDict {
        /// Dictionary JSON path; defaults to the resolved Kotoha user dictionary path.
        #[arg(long)]
        path: Option<PathBuf>,
        #[command(subcommand)]
        command: UserDictCommands,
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
    candidates: Option<Vec<String>>,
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
    #[cfg(feature = "neural")]
    prompt_format: PromptFormat,
    nbest: usize,
    prefix: Option<String>,
    use_history: bool,
    history_boost: i32,
    use_context: bool,
    #[cfg(feature = "neural")]
    ngl: i32,
    #[cfg(feature = "neural")]
    threads: i32,
    #[cfg(feature = "neural")]
    max_rounds: usize,
    #[cfg(feature = "neural")]
    search_alternatives: bool,
    #[cfg(feature = "neural")]
    top_k: usize,
    #[cfg(feature = "neural")]
    lattice_weight: f32,
    #[cfg(feature = "neural")]
    model: Option<PathBuf>,
}

/// The hybrid pipeline: context tiers -> lattice draft -> neural verification.
struct Pipeline<'a> {
    lexicon: &'a dyn Lexicon,
    options: PipelineOptions,
    context: Option<ContextManager>,
    #[cfg(feature = "neural")]
    engine: Option<AnyNeuralEngine>,
}

impl<'a> Pipeline<'a> {
    fn new(lexicon: &'a dyn Lexicon, options: PipelineOptions) -> Result<Self, Box<dyn Error>> {
        #[cfg(feature = "neural")]
        let engine = if options.mode.is_neural() {
            let model = options
                .model
                .clone()
                .ok_or("--mode speculative/rescore/hybrid requires --model")?;
            Some(AnyNeuralEngine::open(LlamaEngineConfig {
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
        #[cfg(not(feature = "neural"))]
        if options.mode.is_neural() {
            return Err("kotoha-cli was built without the neural feature".into());
        }
        let context = options
            .use_context
            .then(open_conversion_context)
            .transpose()?;
        Ok(Self {
            lexicon,
            options,
            context,
            #[cfg(feature = "neural")]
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
    fn hints(
        &mut self,
        request: &ConversionRequest<'_>,
    ) -> Result<Option<ContextHints>, Box<dyn Error>> {
        let Some(context) = self.context.as_mut() else {
            return Ok(None);
        };
        let mut hints = ContextHints::resolve(
            request.reading,
            request.context,
            request.app_domain,
            request.history,
        )?;
        context.set_focus("", None, Some(request.context), false);
        let snapshot = context.build_snapshot(&normalize_reading(request.reading))?;
        hints.merge_dynamic_entries(snapshot.dynamic_entries);
        Ok(Some(hints))
    }

    /// Merges `--use-history` boosts with the accepted history boosts.
    fn boosts(
        &self,
        request: &ConversionRequest<'_>,
        hints: Option<&ContextHints>,
    ) -> Option<HistoryBoosts> {
        let mut boosts = self
            .options
            .use_history
            .then(|| make_boosts(request.history, self.options.history_boost));
        if let Some(hints) = hints.filter(|hints| !hints.history_boosts.is_empty()) {
            boosts.get_or_insert_with(HistoryBoosts::new).extend(
                hints
                    .history_boosts
                    .iter()
                    .map(|(key, boost)| (key.clone(), *boost)),
            );
        }
        boosts
    }

    /// Lattice paths with the context tiers applied.
    fn lattice_paths(
        &mut self,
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
                .into_iter()
                .next()
                .map_or_else(String::new, |path| path.surface));
        }

        #[cfg(not(feature = "neural"))]
        return Err("kotoha-cli was built without the neural feature".into());

        #[cfg(feature = "neural")]
        {
            let hints = self.hints(request)?;
            let format = self.options.prompt_format;
            // Merge `--use-history` exact-match boosts with the context-tier boosts
            // for every prompt format, so ZenzV3/KotohaZenz lattice drafts observe
            // the same history as KotohaV1 instead of a default-constructed lattice.
            let boosts = self.boosts(request, hints.as_ref());
            let options = ConvertOptions {
                prefix_constraint: self.options.prefix.as_deref(),
                history_boosts: boosts.as_ref(),
                dynamic_entries: hints
                    .as_ref()
                    .map_or_else(Vec::new, |hints| hints.dynamic_entries.clone()),
                ..ConvertOptions::default()
            };
            let lexicon = self.lexicon;
            let engine = self
                .engine
                .as_mut()
                .ok_or("speculative/rescore/hybrid mode requires --model")?;
            let engine = match engine {
                AnyNeuralEngine::Llama(engine) => engine.as_mut(),
                AnyNeuralEngine::Kotoha(engine) => {
                    let spans = hints.as_ref().map_or(&[][..], |h| h.spans.as_slice());
                    return convert_with_spans(
                        &normalized,
                        request.context,
                        spans,
                        |reading, context| {
                            let dag = Lattice::extract_dag(lexicon, reading, options.clone());
                            let result = engine.convert(&dag, context, request.app_domain, 1)?;
                            Ok(result
                                .candidates
                                .into_iter()
                                .next()
                                .map_or_else(String::new, |c| c.surface))
                        },
                    );
                }
            };
            match self.options.mode {
                ConvertMode::Lattice => unreachable!("lattice mode already converted"),
                ConvertMode::Speculative => {
                    let mut converter = SpeculativeConverter::new(engine, lexicon, format)
                        .with_max_rounds(self.options.max_rounds)
                        .with_alternative_search(self.options.search_alternatives);
                    convert_neural(
                        format,
                        &normalized,
                        request,
                        hints.as_ref(),
                        &options,
                        |input, options| {
                            Ok(converter
                                .convert_with_metadata(input, format, options)?
                                .surface)
                        },
                    )
                }
                ConvertMode::Rescore => {
                    let mut rescorer = LatticeRescorer::new(engine, lexicon, format)
                        .with_lattice_weight(self.options.lattice_weight);
                    convert_neural(
                        format,
                        &normalized,
                        request,
                        hints.as_ref(),
                        &options,
                        |input, options| {
                            let result = rescorer.rescore_with_metadata(
                                input,
                                format,
                                self.options.top_k,
                                options,
                            )?;
                            Ok(result
                                .candidates
                                .into_iter()
                                .next()
                                .map_or_else(String::new, |candidate| candidate.surface))
                        },
                    )
                }
                ConvertMode::Hybrid => {
                    let mut converter = NeuralHybridConverter::new(engine, lexicon, format)
                        .with_lattice_weight(self.options.lattice_weight);
                    convert_neural(
                        format,
                        &normalized,
                        request,
                        hints.as_ref(),
                        &options,
                        |input, options| {
                            Ok(converter
                                .convert_with_metadata(input, format, self.options.top_k, options)?
                                .surface)
                        },
                    )
                }
            }
        }
    }
    fn convert_jsonl_request(
        &mut self,
        request: &ConversionRequest<'_>,
    ) -> Result<JsonlResponse, Box<dyn Error>> {
        let (output, candidates) = if self.mode() == ConvertMode::Lattice && self.options.nbest > 1
        {
            let candidates: Vec<_> = self
                .lattice_paths(request, self.options.nbest)?
                .into_iter()
                .map(|path| path.surface)
                .collect();
            (
                candidates.first().cloned().unwrap_or_default(),
                Some(candidates),
            )
        } else {
            (self.convert(request)?, None)
        };
        Ok(JsonlResponse {
            output,
            candidates,
            error: None,
        })
    }
}

fn open_conversion_context() -> Result<ContextManager, Box<dyn Error>> {
    let config = KotohaConfig::load();
    let lookup = |key: &str| std::env::var(key).ok();
    let mut context = ContextManager::in_memory()?;
    // Explicit per-request history remains isolated to ContextHints.
    context.set_history_enabled(false);
    context.set_special_dict_options(SpecialDictOptions {
        seiyuu_aliases: config.enable_seiyuu_aliases,
        slang_conversions: config.enable_slang_conversions,
        otaku_correction: config.enable_otaku_correction,
    });
    context.set_convenience_conversions_enabled(config.enable_convenience_conversions);
    context.configure_model_aliases(
        config.enable_ai_model_aliases,
        kotoha_config::ai_models_cache_path(lookup),
        false,
    );
    if let Some(path) = config.user_dict_path(lookup)
        && let Err(error) = context.load_user_dict(&path)
    {
        eprintln!("kotoha-cli: could not load user dictionary: {error}");
    }
    Ok(context)
}

#[cfg(feature = "neural")]
fn convert_neural(
    format: PromptFormat,
    reading: &str,
    request: &ConversionRequest<'_>,
    hints: Option<&ContextHints>,
    options: &ConvertOptions<'_>,
    mut convert: impl FnMut(PromptInput<'_>, &ConvertOptions<'_>) -> Result<String, Box<dyn Error>>,
) -> Result<String, Box<dyn Error>> {
    if format == PromptFormat::KotohaV1 {
        let mut input = PromptInput::new(reading, request.context);
        if let Some(hints) = hints {
            input = input.with_metadata(request.app_domain, &hints.rag_context);
        }
        return convert(input, options);
    }

    let spans = hints.map_or(&[][..], |hints| hints.spans.as_slice());
    convert_with_spans(reading, request.context, spans, |reading, context| {
        let mut input = PromptInput::new(reading, context);
        if format == PromptFormat::KotohaZenz {
            input = input.with_metadata(
                request.app_domain,
                hints.map_or("", |hints| hints.rag_context.as_str()),
            );
        }
        convert(input, options)
    })
}

/// Uses the committed surfaces verbatim and sends the intervening segments to
/// the model with the caller's context and the conversion emitted so far.
#[cfg(feature = "neural")]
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
#[cfg(feature = "neural")]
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
        Commands::Dag(args) => dag::run(args),
        Commands::Config { command } => config_command(command),
        Commands::Compile {
            mozc_dir,
            sudachi_dir,
            out,
            overlay,
            json,
        } => compile_command(&mozc_dir, sudachi_dir.as_deref(), &out, &overlay, json),
        Commands::Convert {
            dict,
            nbest,
            jsonl,
            prefix,
            use_history,
            history_boost,
            model,
            prompt_format,
            mode,
            ngl,
            threads,
            max_rounds,
            search_alternatives,
            top_k,
            lattice_weight,
            use_context,
            reading,
        } => {
            #[cfg(not(feature = "neural"))]
            let _ = prompt_format;
            let mode = mode.unwrap_or(if model.is_some() {
                ConvertMode::Speculative
            } else {
                ConvertMode::Lattice
            });
            if search_alternatives && (mode != ConvertMode::Speculative || model.is_none()) {
                return Err("--search-alternatives requires speculative mode and --model".into());
            }
            #[cfg(feature = "neural")]
            let lattice_weight = lattice_weight.unwrap_or(match mode {
                ConvertMode::Hybrid => 0.35,
                _ => 0.0,
            });
            #[cfg(not(feature = "neural"))]
            let _ = (ngl, threads, max_rounds, top_k, lattice_weight);
            convert_command(
                &dict,
                PipelineOptions {
                    mode,
                    #[cfg(feature = "neural")]
                    prompt_format: prompt_format.resolve(model.as_deref()),
                    nbest,
                    prefix,
                    use_history,
                    history_boost,
                    use_context,
                    #[cfg(feature = "neural")]
                    ngl,
                    #[cfg(feature = "neural")]
                    threads,
                    #[cfg(feature = "neural")]
                    max_rounds,
                    #[cfg(feature = "neural")]
                    search_alternatives,
                    #[cfg(feature = "neural")]
                    top_k,
                    #[cfg(feature = "neural")]
                    lattice_weight,
                    #[cfg(feature = "neural")]
                    model,
                },
                jsonl,
                reading.as_deref(),
            )
        }
        Commands::ImportMozkey { input, history_db } => {
            let history_db = match history_db {
                Some(path) => path,
                None => default_history_db_path()?,
            };
            if let Some(parent) = history_db
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent)?;
            }
            println!(
                "{}",
                serde_json::to_string(&mozkey::import(&input, &history_db)?)?
            );
            Ok(())
        }
        Commands::UserDict { path, command } => user_dict_command(path, command),
        Commands::Live { dict, romaji } => live_command(&dict, &romaji),
    }
}

fn default_history_db_path() -> Result<PathBuf, Box<dyn Error>> {
    let lookup = kotoha_config::env_lookup;
    let config = KotohaConfig::default()
        .with_env_overrides(lookup)
        .expand_home(lookup);
    let path = config
        .history_path(lookup)
        .ok_or("the resolved history database is in-memory; pass --history-db")?;
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(path)
}

fn default_user_dict_path() -> Result<PathBuf, Box<dyn Error>> {
    let lookup = kotoha_config::env_lookup;
    KotohaConfig::load()
        .user_dict_path(lookup)
        .ok_or_else(|| "no platform user dictionary path is available".into())
}

fn user_dict_command(
    path: Option<PathBuf>,
    command: UserDictCommands,
) -> Result<(), Box<dyn Error>> {
    let path = match path {
        Some(path) => path,
        None => default_user_dict_path()?,
    };
    let mut dict = UserDict::load(&path)?;
    match command {
        UserDictCommands::List => {
            println!("{}", serde_json::to_string_pretty(dict.entries())?);
        }
        UserDictCommands::Add {
            reading,
            surface,
            pos,
            comment,
        } => {
            let added = dict.add_or_update(UserDictEntry {
                reading,
                surface,
                pos: pos.unwrap_or_else(|| "名詞".to_owned()),
                comment: comment.unwrap_or_default(),
            });
            if !added {
                return Err("reading and surface must not be empty".into());
            }
            dict.save()?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({"entries": dict.entries().len()}))?
            );
        }
        UserDictCommands::Remove { reading, surface } => {
            let removed = dict.remove(&reading, &surface);
            dict.save()?;
            println!(
                "{}",
                serde_json::to_string(
                    &serde_json::json!({"removed": removed, "entries": dict.entries().len()})
                )?
            );
            if !removed {
                return Err("no matching user dictionary entry".into());
            }
        }
        UserDictCommands::ImportMozc { input } => {
            let imported = dict.import_mozc_tsv(&std::fs::read_to_string(input)?);
            dict.save()?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({"imported": imported}))?
            );
        }
        UserDictCommands::ImportMozkey { input } => {
            let mut imported = 0;
            let mut skipped = 0;
            for line in std::fs::read_to_string(input)?.lines() {
                if let Some((reading, surface)) = mozkey::parse_row(line) {
                    if dict.add_or_update(UserDictEntry {
                        reading: reading.into_owned(),
                        surface: surface.into_owned(),
                        pos: "名詞".to_owned(),
                        comment: String::new(),
                    }) {
                        imported += 1;
                    } else {
                        skipped += 1;
                    }
                } else {
                    skipped += 1;
                }
            }
            dict.save()?;
            println!(
                "{}",
                serde_json::to_string(
                    &serde_json::json!({"imported": imported, "skipped": skipped})
                )?
            );
        }
    }
    Ok(())
}

fn load_config_file_for_edit() -> Result<KotohaConfig, Box<dyn Error>> {
    let path = kotoha_config::config_path().ok_or("no platform configuration path is available")?;
    match std::fs::read_to_string(&path) {
        Ok(contents) => Ok(KotohaConfig::from_json(&contents)?),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(KotohaConfig::default()),
        Err(error) => Err(error.into()),
    }
}

fn config_command(command: ConfigCommands) -> Result<(), Box<dyn Error>> {
    match command {
        ConfigCommands::Path => {
            let path = kotoha_config::config_path()
                .ok_or("no platform configuration path is available")?;
            println!("{}", path.display());
        }
        ConfigCommands::Show => {
            println!("{}", KotohaConfig::load().to_pretty_json());
        }
        ConfigCommands::Get { key } => {
            if !KotohaConfig::all_keys().contains(&key.as_str()) {
                return Err(format!(
                    "unknown config key {key:?}; expected one of: {}",
                    KotohaConfig::all_keys().join(", ")
                )
                .into());
            }
            println!(
                "{}",
                KotohaConfig::load()
                    .get_field(&key)
                    .unwrap_or_else(|| "null".to_owned())
            );
        }
        ConfigCommands::Set { key, value } => {
            let mut config = load_config_file_for_edit()?;
            config.set_field(&key, &value)?;
            config.save()?;
            println!(
                "{key}={}",
                config.get_field(&key).unwrap_or_else(|| "null".to_owned())
            );
        }
        ConfigCommands::Reset => {
            let config = KotohaConfig::default();
            config.save()?;
            let path = kotoha_config::config_path()
                .ok_or("no platform configuration path is available")?;
            println!("reset {}", path.display());
        }
        ConfigCommands::Preset { preset } => {
            let mut config = load_config_file_for_edit()?;
            config.composition_style = match preset {
                ConfigPreset::Live => CompositionStyle::Live,
                ConfigPreset::Mozc | ConfigPreset::Mozkey => CompositionStyle::Mozc,
            };
            config.auto_commit_on_sentence_end = false;
            config.enable_history = true;
            config.enable_auto_learning = true;
            config.enable_predictions = true;
            config.enable_typo_correction = true;
            config.max_candidates = 9;
            config.save()?;
            println!("preset {}", config.composition_style.as_str());
        }
    }
    Ok(())
}

fn compile_command(
    mozc_dir: &Path,
    sudachi_dir: Option<&Path>,
    out: &Path,
    overlays: &[PathBuf],
    json: bool,
) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let overlay_refs: Vec<_> = overlays.iter().map(PathBuf::as_path).collect();
    let stats = if let Some(dir) = sudachi_dir {
        compile_mozc_and_sudachi_dir(mozc_dir, dir, out, &overlay_refs)?
    } else {
        compile_mozc_dir(mozc_dir, out, &overlay_refs)?
    };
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

/// Clap value parser for `--lattice-weight`: rejects NaN, infinite, and
/// negative weights so a nonsense neural/lattice mixture fails at startup.
fn parse_lattice_weight(value: &str) -> Result<f32, String> {
    let weight: f32 = value
        .parse()
        .map_err(|_| format!("invalid lattice weight: {value:?}"))?;
    if !weight.is_finite() {
        return Err(format!("lattice weight must be finite, got {weight}"));
    }
    if weight < 0.0 {
        return Err(format!("lattice weight must be >= 0.0, got {weight}"));
    }
    Ok(weight)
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
        let response = serde_json::from_str::<JsonlRequest>(&line)
            .map_err(|error| Box::new(error) as Box<dyn Error>)
            .and_then(|request| {
                pipeline.convert_jsonl_request(&ConversionRequest {
                    reading: &request.input,
                    context: &request.context,
                    history: &request.history,
                    app_domain: &request.app_domain,
                })
            })
            .unwrap_or_else(|error| JsonlResponse {
                output: String::new(),
                candidates: None,
                error: Some(error.to_string()),
            });
        serde_json::to_writer(&mut output, &response)?;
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

    #[cfg(feature = "neural")]
    #[test]
    fn composed_left_context_appends_emitted_text_only_when_present() {
        assert_eq!(
            composed_left_context("お世話になった", ""),
            "お世話になった"
        );
        assert_eq!(
            composed_left_context("お世話になった", "佳苗"),
            "お世話になった佳苗"
        );
        assert_eq!(composed_left_context("", "佳苗"), "佳苗");
    }

    #[cfg(feature = "neural")]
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

    #[cfg(feature = "neural")]
    #[test]
    fn automatic_prompt_format_uses_model_name_and_explicit_format_overrides_it() {
        let kotoha = Some(Path::new("Kotoha-LFM2-350M.gguf"));
        let zenz = Some(Path::new("zenz-v3.gguf"));
        assert_eq!(
            PromptFormatArg::Auto.resolve(kotoha),
            PromptFormat::KotohaV1
        );
        assert_eq!(PromptFormatArg::Auto.resolve(zenz), PromptFormat::ZenzV3);
        assert_eq!(PromptFormatArg::Auto.resolve(None), PromptFormat::ZenzV3);
        assert_eq!(
            PromptFormatArg::ZenzV3.resolve(kotoha),
            PromptFormat::ZenzV3
        );
        assert_eq!(
            PromptFormatArg::KotohaV1.resolve(zenz),
            PromptFormat::KotohaV1
        );
        assert_eq!(
            PromptFormatArg::KotohaZenz.resolve(zenz),
            PromptFormat::KotohaZenz
        );
        assert_eq!(
            PromptFormatArg::Auto.resolve(Some(Path::new("kotoha-ultra-310m-v1-Q8_0.gguf"))),
            PromptFormat::KotohaZenz
        );
    }

    #[cfg(feature = "neural")]
    #[test]
    fn kotoha_zenz_carries_metadata_through_span_conversion() {
        let history = [HistoryPair {
            reading: "カナエ".into(),
            surface: "佳苗".into(),
        }];
        let request = ConversionRequest {
            reading: "かなえさんです",
            context: "先ほどは",
            history: &history,
            app_domain: "chat",
        };
        let hints = ContextHints::resolve(
            request.reading,
            request.context,
            request.app_domain,
            &history,
        )
        .expect("resolve");
        let mut calls = 0;
        let output = convert_neural(
            PromptFormat::KotohaZenz,
            request.reading,
            &request,
            Some(&hints),
            &ConvertOptions::default(),
            |input, _| {
                calls += 1;
                assert_eq!(
                    input,
                    PromptInput::new("さんです", "先ほどは佳苗")
                        .with_metadata("chat", "かなえ=佳苗")
                );
                Ok("です".to_owned())
            },
        )
        .expect("convert");
        assert_eq!(calls, 1);
        assert_eq!(output, "佳苗です");
    }

    #[cfg(feature = "neural")]
    #[test]
    fn zenz_formats_forward_history_options_instead_of_defaults() {
        for format in [PromptFormat::ZenzV3, PromptFormat::KotohaZenz] {
            let history = [HistoryPair {
                reading: "カナエ".into(),
                surface: "佳苗".into(),
            }];
            let request = ConversionRequest {
                reading: "かなえさん",
                context: "",
                history: &history,
                app_domain: "chat",
            };
            let hints = ContextHints::resolve(
                request.reading,
                request.context,
                request.app_domain,
                &history,
            )
            .expect("resolve");
            let boosts = make_boosts(request.history, -500);
            let options = ConvertOptions {
                dynamic_entries: hints.dynamic_entries.clone(),
                history_boosts: Some(&boosts),
                ..ConvertOptions::default()
            };
            let mut calls = 0;
            convert_neural(
                format,
                request.reading,
                &request,
                Some(&hints),
                &options,
                |_, draft_options| {
                    calls += 1;
                    assert_eq!(
                        draft_options.history_boosts, options.history_boosts,
                        "{format:?} must forward history boosts to the lattice"
                    );
                    assert_eq!(
                        draft_options.dynamic_entries.len(),
                        options.dynamic_entries.len(),
                        "{format:?} must forward dynamic entries to the lattice"
                    );
                    Ok("model output".to_owned())
                },
            )
            .expect("convert");
            assert!(calls > 0, "{format:?} never invoked the converter");
        }
    }

    #[cfg(feature = "neural")]
    #[test]
    fn zenz_formats_forward_use_history_boosts_without_context_tiers() {
        for format in [PromptFormat::ZenzV3, PromptFormat::KotohaZenz] {
            let history = [HistoryPair {
                reading: "キョウ".into(),
                surface: "今日".into(),
            }];
            let request = ConversionRequest {
                reading: "きょう",
                context: "",
                history: &history,
                app_domain: "",
            };
            let boosts = make_boosts(request.history, -500);
            let options = ConvertOptions {
                history_boosts: Some(&boosts),
                ..ConvertOptions::default()
            };
            let mut calls = 0;
            convert_neural(
                format,
                request.reading,
                &request,
                None,
                &options,
                |_, draft_options| {
                    calls += 1;
                    assert_eq!(
                        draft_options.history_boosts.and_then(
                            |boosts| boosts.get(&("きょう".to_owned(), "今日".to_owned()))
                        ),
                        Some(&-500),
                        "{format:?} must forward --use-history boosts to the lattice"
                    );
                    Ok("model output".to_owned())
                },
            )
            .expect("convert");
            assert_eq!(calls, 1);
        }
    }

    #[cfg(feature = "neural")]
    #[test]
    fn kotoha_receives_the_whole_reading_with_guarded_history_and_domain() {
        let history = [
            HistoryPair {
                reading: "カナエ".into(),
                surface: "佳苗".into(),
            },
            HistoryPair {
                reading: "アライ".into(),
                surface: "荒井".into(),
            },
            HistoryPair {
                reading: "ナカノ".into(),
                surface: "中野".into(),
            },
        ];
        let request = ConversionRequest {
            reading: "かなえさんとなかのさんがふくをあらいます",
            context: "先ほどは",
            history: &history,
            app_domain: "chat",
        };
        let hints = ContextHints::resolve(
            request.reading,
            request.context,
            request.app_domain,
            &history,
        )
        .expect("resolve");
        assert_eq!(hints.spans.len(), 2);
        let options = ConvertOptions {
            dynamic_entries: hints.dynamic_entries.clone(),
            history_boosts: Some(&hints.history_boosts),
            ..ConvertOptions::default()
        };
        let mut calls = 0;
        let output = convert_neural(
            PromptFormat::KotohaV1,
            request.reading,
            &request,
            Some(&hints),
            &options,
            |input, draft_options| {
                calls += 1;
                assert_eq!(
                    input,
                    PromptInput::new(request.reading, "先ほどは")
                        .with_metadata("chat", "なかの=中野; かなえ=佳苗")
                );
                assert_eq!(draft_options.dynamic_entries, options.dynamic_entries);
                assert_eq!(draft_options.history_boosts, options.history_boosts);
                assert!(
                    draft_options
                        .dynamic_entries
                        .iter()
                        .all(|entry| entry.surface != "荒井")
                );
                Ok("model output".to_owned())
            },
        )
        .expect("convert");
        assert_eq!(calls, 1);
        assert_eq!(output, "model output");
    }
}
