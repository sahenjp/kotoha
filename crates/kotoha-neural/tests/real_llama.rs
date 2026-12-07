use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use kotoha_core::kata_to_hira;
use kotoha_dict::CompiledDict;
use kotoha_neural::speculative::completion_budget;
use kotoha_neural::{
    CompiledDictLexicon, LatticeRescorer, LlamaEngine, LlamaEngineConfig, NeuralError, PromptFormat,
    PromptInput, SpeculativeConverter,
};

const MAX_ROUNDS: usize = 4;

fn model_path() -> PathBuf {
    std::env::var_os("KOTOHA_TEST_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/lib/mozkey-ibg/models/zenz-v3.2-small-Q5_K_M.gguf"))
}

fn dict_path() -> PathBuf {
    std::env::var_os("KOTOHA_TEST_KDICT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/mozc.kdict"))
}

fn test_assets() -> Option<(PathBuf, PathBuf)> {
    let model = model_path();
    let dict = dict_path();
    (model.is_file() && dict.is_file()).then_some((model, dict))
}

fn engine_config(model: PathBuf) -> LlamaEngineConfig {
    LlamaEngineConfig {
        model_path: model,
        n_ctx: 2048,
        n_gpu_layers: 99,
        n_threads: 4,
        add_special: false,
        parse_special: true,
    }
}

fn greedy_convert(
    model: PathBuf,
    reading: &str,
    context: &str,
) -> (String, Duration) {
    let mut engine = LlamaEngine::new(engine_config(model)).expect("open llama model");
    let prompt = PromptFormat::ZenzV3.render(PromptInput::new(reading, context));
    let prompt_tokens = engine.tokenize(&prompt).expect("tokenize prompt");
    let stop_tokens = engine
        .stop_tokens_for_strings(PromptFormat::ZenzV3.stop_strings())
        .expect("tokenize stop strings");
    let started = Instant::now();
    let generated = engine
        .generate_greedy(&prompt_tokens, completion_budget(reading), &stop_tokens)
        .expect("greedy generation");
    let latency = started.elapsed();
    (
        engine.detokenize(&generated).expect("detokenize greedy"),
        latency,
    )
}

fn speculative_convert(
    engine: &mut LlamaEngine,
    lexicon: &CompiledDictLexicon<'_>,
    reading: &str,
    context: &str,
) -> kotoha_neural::SpeculativeConversion {
    SpeculativeConverter::new(engine, lexicon, PromptFormat::ZenzV3)
        .with_max_rounds(MAX_ROUNDS)
        .convert(reading, context)
        .expect("speculative conversion")
}

#[test]
fn real_llama_speculative_rescorer_and_cache() {
    let Some((model, dict_path)) = test_assets() else {
        eprintln!(
            "SKIP real_llama_speculative_rescorer_and_cache: missing model or dictionary \
             (set KOTOHA_TEST_GGUF/KOTOHA_TEST_KDICT)"
        );
        return;
    };
    let dict = CompiledDict::open(&dict_path).expect("open compiled dictionary");
    let lexicon = CompiledDictLexicon(&dict);

    let cases = [
        ("きょうはいいてんきです", ""),
        ("きしゃのきしゃがきしゃできしゃした", ""),
    ];

    for (reading, context) in cases {
        let (greedy_surface, greedy_latency) = greedy_convert(model.clone(), reading, context);

        let mut engine = LlamaEngine::new(engine_config(model.clone())).expect("open llama model");
        let speculative = speculative_convert(&mut engine, &lexicon, reading, context);
        let repeated = speculative_convert(&mut engine, &lexicon, reading, context);

        println!(
            "BENCH reading={reading} greedy_ms={:.3} speculative_ms={:.3} rounds={} verify_calls={} greedy={:?} speculative={:?} repeated_cache_hit={} oov={}",
            greedy_latency.as_secs_f64() * 1000.0,
            speculative.latency.as_secs_f64() * 1000.0,
            speculative.rounds,
            speculative.verify_calls,
            greedy_surface,
            speculative.surface,
            repeated.max_cached_prefix_tokens,
            speculative.used_oov_fallback,
        );

        assert!(
            !greedy_surface.is_empty(),
            "greedy output must not be empty"
        );
        assert_eq!(
            speculative.surface, greedy_surface,
            "1-pass verified speculative conversion must preserve greedy neural output"
        );
        assert!(speculative.verify_calls <= MAX_ROUNDS);
        assert!(
            repeated.max_cached_prefix_tokens > 0,
            "repeated conversion must reuse a nonzero prefix KV cache"
        );
    }

    let mut engine = LlamaEngine::new(engine_config(model)).expect("open llama model");
    let reading = "きょうはいいてんきです";
    let mut rescorer = LatticeRescorer::new(&mut engine, &lexicon, PromptFormat::ZenzV3);
    let rescored = rescorer.rescore(reading, "", 20).expect("rescore lattice");
    println!(
        "BENCH rescore_ms={:.3} candidates={}",
        rescored.latency.as_secs_f64() * 1000.0,
        rescored.candidates.len()
    );
    for (rank, candidate) in rescored.candidates.iter().take(5).enumerate() {
        println!(
            "RESCORE rank={} surface={:?} neural_logprob={:.4} lattice_cost={} score={:.4}",
            rank + 1,
            candidate.surface,
            candidate.neural_logprob,
            candidate.lattice_cost,
            candidate.score
        );
    }
    assert!(!rescored.candidates.is_empty());
    assert_eq!(rescored.candidates[0].surface, "今日はいい天気です");
    assert!(
        rescored
            .candidates
            .iter()
            .all(|candidate| candidate.neural_logprob.is_finite())
    );
    assert!(
        rescored
            .candidates
            .windows(2)
            .all(|pair| pair[0].score >= pair[1].score)
    );

    let ajimee_reading = kata_to_hira("ノイライガクルヨウニ");
    let ajimee_context = "きっかけで、漫画の仕事";
    let ajimee = speculative_convert(&mut engine, &lexicon, &ajimee_reading, ajimee_context);
    println!(
        "BENCH ajimee_reading={} speculative_ms={:.3} rounds={} surface={:?}",
        ajimee_reading,
        ajimee.latency.as_secs_f64() * 1000.0,
        ajimee.rounds,
        ajimee.surface
    );
    assert!(!ajimee.surface.is_empty());
}

#[test]
fn real_llama_preserves_cache_after_oversized_inputs() {
    let model = model_path();
    if !model.is_file() {
        eprintln!("SKIP real_llama_preserves_cache_after_oversized_inputs: missing model");
        return;
    }
    let mut config = engine_config(model);
    config.n_ctx = 128;
    let mut engine = LlamaEngine::new(config).expect("open llama model");
    let prompt = PromptFormat::ZenzV3.render(PromptInput::new("きょうはいいてんきです", ""));
    let normal = engine.tokenize(&prompt).expect("tokenize normal prompt");
    assert!(normal.len() > 2);
    let warm = engine.verify_draft(&normal, &[], &[]).expect("warm KV cache");

    // Diverge early so premature trimming would discard most of the warm prefix.
    let different_token = i32::from(normal[1] == 0);
    let mut oversized = vec![normal[0]];
    oversized.resize(4096, different_token);
    assert!(matches!(
        engine.verify_draft(&oversized, &[], &[]),
        Err(NeuralError::Shim(-24))
    ));
    let after = engine
        .verify_draft(&normal, &[], &[])
        .expect("normal verification after oversized prompt");
    assert_eq!(after.correction_token, warm.correction_token);
    assert_eq!(after.cached_prefix_tokens as usize, normal.len() - 1);

    assert!(matches!(
        engine.score_candidate(&oversized, &[]),
        Err(NeuralError::Shim(-24))
    ));
    assert!(
        engine
            .score_candidate(&normal, &[])
            .expect("normal scoring after oversized prompt")
            .is_finite()
    );
    assert!(matches!(
        engine.generate_greedy(&oversized, 1, &[]),
        Err(NeuralError::Shim(-24))
    ));
    assert_eq!(
        engine
            .generate_greedy(&normal, 1, &[])
            .expect("normal generation after oversized prompt"),
        [warm.correction_token]
    );
}

#[test]
fn real_llama_rescores_with_lfm2_hybrid_memory() {
    let models = Path::new("/home/sahen/Projects/IME/data/models");
    let name = "LFM2-350M-Q4_K_M.gguf";
    let model = [models.join(name), models.join("gguf").join(name)]
        .into_iter()
        .find(|model| model.is_file());
    let dict = dict_path();
    let Some(model) = model.filter(|_| dict.is_file()) else {
        eprintln!("SKIP real_llama_rescores_with_lfm2_hybrid_memory: missing model or dictionary");
        return;
    };

    let mut engine = LlamaEngine::new(engine_config(model)).expect("open LFM2 model");
    let dict = CompiledDict::open(&dict).expect("open compiled dictionary");
    let lexicon = CompiledDictLexicon(&dict);
    let mut rescorer = LatticeRescorer::new(&mut engine, &lexicon, PromptFormat::ZenzV3);
    let result = rescorer
        .rescore("きょうはいいてんきです", "", 3)
        .expect("rescore three candidates with LFM2");
    assert_eq!(result.candidates.len(), 3);
    assert!(
        result
            .candidates
            .iter()
            .all(|candidate| candidate.neural_logprob.is_finite())
    );
}
