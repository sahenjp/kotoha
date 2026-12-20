use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, DynamicEntry, HistoryBoosts, MemoryLexicon, kata_to_hira};
use kotoha_dict::CompiledDict;
use kotoha_neural::speculative::completion_budget;
use kotoha_neural::{
    CompiledDictLexicon, HybridConverter, LatticeRescorer, LlamaEngine, LlamaEngineConfig,
    NeuralError, PromptFormat, PromptInput, SpeculativeConverter,
};

const MAX_ROUNDS: usize = 4;

// Concurrent llama tests can crash in the NVIDIA Vulkan compiler during process shutdown.
static REAL_LLAMA_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_real_llama_test() -> MutexGuard<'static, ()> {
    REAL_LLAMA_TEST_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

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
        n_gpu_layers: std::env::var("KOTOHA_TEST_NGL")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0),
        n_threads: 4,
        add_special: false,
        parse_special: true,
    }
}

fn greedy_convert(model: PathBuf, reading: &str, context: &str) -> (String, Duration) {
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
fn real_llama_alternative_search_preserves_the_greedy_cache() {
    let Some((model, dict_path)) = test_assets() else {
        return;
    };
    let _guard = lock_real_llama_test();
    let dict = CompiledDict::open(&dict_path).expect("open compiled dictionary");
    let lexicon = CompiledDictLexicon(&dict);
    let format = PromptFormat::ZenzV3;
    let reading = "はしでたべる";
    let context = "食事には";
    let mut engine = LlamaEngine::new(engine_config(model)).expect("open llama model");
    let greedy = speculative_convert(&mut engine, &lexicon, reading, context);
    let searched = SpeculativeConverter::new(&mut engine, &lexicon, format)
        .with_alternative_search(true)
        .convert(reading, context)
        .expect("alternative search");
    assert!(searched.verify_calls > 0);
    assert!(!searched.surface.is_empty());

    let prompt = engine
        .tokenize_prompt(PromptInput::new(reading, context), format)
        .expect("tokenize prompt");
    let mut score = |surface: &str| {
        let tokens = engine
            .tokenize_with_options(surface, false, true)
            .expect("tokenize surface");
        engine.score_candidate(&prompt, &tokens).expect("EOS score")
    };
    assert!(score(&searched.surface) >= score(&greedy.surface));

    let cached = speculative_convert(&mut engine, &lexicon, reading, context);
    assert_eq!(cached.verify_calls, 0);
    assert_eq!(cached.surface, greedy.surface);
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
    let _guard = lock_real_llama_test();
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
            "BENCH reading={reading} greedy_ms={:.3} speculative_ms={:.3} rounds={} verify_calls={} greedy={:?} speculative={:?} repeated_us={:.3} oov={}",
            greedy_latency.as_secs_f64() * 1000.0,
            speculative.latency.as_secs_f64() * 1000.0,
            speculative.rounds,
            speculative.verify_calls,
            greedy_surface,
            speculative.surface,
            repeated.latency.as_secs_f64() * 1_000_000.0,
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
        assert_eq!(repeated.surface, speculative.surface);
        assert_eq!((repeated.rounds, repeated.verify_calls), (0, 0));
        assert_eq!(repeated.total_evaluated_tokens, 0);
        engine.clear_conversion_cache();
        let uncached = speculative_convert(&mut engine, &lexicon, reading, context);
        assert_eq!(uncached.surface, greedy_surface);
        assert!(uncached.verify_calls > 0);
    }

    let mut engine = LlamaEngine::new(engine_config(model)).expect("open llama model");
    for reading in ["あ", "ん", "はい", "おやすみなさい", "ASCII-123"] {
        let bypassed = speculative_convert(&mut engine, &lexicon, reading, "");
        println!(
            "BENCH reading={reading} bypass_us={:.3} surface={:?}",
            bypassed.latency.as_secs_f64() * 1_000_000.0,
            bypassed.surface
        );
        assert_eq!(bypassed.surface, reading);
        assert_eq!((bypassed.rounds, bypassed.verify_calls), (0, 0));
    }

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
fn real_llama_hybrid_fast_path_and_ambiguous_rescore() {
    let model = model_path();
    if !model.is_file() {
        eprintln!("SKIP real_llama_hybrid_fast_path_and_ambiguous_rescore: missing model");
        return;
    }
    let _guard = lock_real_llama_test();
    let reading = "きょうはいいてんきです";
    let correct = "今日はいい天気です";
    let wrong = "今日はいい天気だ";

    let mut fast_lexicon = MemoryLexicon::new();
    fast_lexicon.insert(reading, correct, 1, 1, 100);
    let mut engine = LlamaEngine::new(engine_config(model.clone())).expect("open llama model");
    let fast = HybridConverter::new(&mut engine, &fast_lexicon, PromptFormat::ZenzV3)
        .convert(reading, "", 4)
        .expect("fast-path hybrid conversion");
    assert_eq!(fast.surface, correct);
    assert!(
        fast.fast_path,
        "neural argmax should accept the lattice draft in one pass: {:?}",
        fast.verified
    );
    assert!(fast.rescored.is_none());
    assert!(
        fast.verified
            .is_some_and(|verified| verified.matched_all && verified.eos_after_draft)
    );

    let mut ambiguous_lexicon = MemoryLexicon::new();
    ambiguous_lexicon.insert(reading, wrong, 1, 1, 100);
    ambiguous_lexicon.insert(reading, correct, 1, 1, 200);
    let mut engine = LlamaEngine::new(engine_config(model.clone())).expect("open llama model");
    let ambiguous = HybridConverter::new(&mut engine, &ambiguous_lexicon, PromptFormat::ZenzV3)
        .convert(reading, "", 2)
        .expect("ambiguous hybrid conversion");
    assert!(!ambiguous.fast_path);
    assert_eq!(ambiguous.surface, correct);
    let rescored = ambiguous.rescored.expect("ambiguous path rescored lattice");
    assert!(
        rescored.shared_prefix_tokens > 0,
        "wrong/correct candidates should share a token prefix"
    );
    assert!(
        rescored
            .candidates
            .iter()
            .all(|candidate| candidate.neural_logprob.is_finite())
    );
}

#[test]
fn real_llama_lcp_suffix_scoring_preserves_relative_differences() {
    let model = model_path();
    if !model.is_file() {
        eprintln!(
            "SKIP real_llama_lcp_suffix_scoring_preserves_relative_differences: missing model"
        );
        return;
    }
    let _guard = lock_real_llama_test();
    let mut engine = LlamaEngine::new(engine_config(model.clone())).expect("open llama model");
    let prompt = PromptFormat::ZenzV3.render(PromptInput::new("きょうはいいてんきです", ""));
    let prompt_tokens = engine.tokenize(&prompt).expect("tokenize prompt");
    let tokens = engine
        .tokenize_with_options("今日はいい天気です", false, true)
        .expect("tokenize candidate material");
    assert!(tokens.len() >= 3, "need shared and divergent tokens");
    let split = tokens.len() - 2;
    let shared = &tokens[..split];
    let cand_a = tokens.clone();
    let mut cand_b = shared.to_vec();
    cand_b.push(tokens[tokens.len() - 1]);

    let fresh_score = |prompt: &[i32], candidate: &[i32]| {
        let mut fresh = LlamaEngine::new(engine_config(model.clone())).expect("open fresh model");
        fresh
            .score_candidate(prompt, candidate)
            .expect("fresh score")
    };
    let full_a = fresh_score(&prompt_tokens, &cand_a);
    let full_b = fresh_score(&prompt_tokens, &cand_b);
    let mut extended_prompt = prompt_tokens.clone();
    extended_prompt.extend_from_slice(shared);
    let suffix_a = fresh_score(&extended_prompt, &cand_a[shared.len()..]);
    let suffix_b = fresh_score(&extended_prompt, &cand_b[shared.len()..]);

    let full_difference = full_a - full_b;
    let suffix_difference = suffix_a - suffix_b;
    assert!(
        (full_difference - suffix_difference).abs() < 2e-4,
        "LCP suffix scoring must preserve score differences: full={full_difference} suffix={suffix_difference}"
    );
    let omitted_a = full_a - suffix_a;
    let omitted_b = full_b - suffix_b;
    assert!(
        (omitted_a - omitted_b).abs() < 2e-4,
        "omitted LCP logprob must be a constant offset: A={omitted_a} B={omitted_b}"
    );

    let shared_logprob = engine
        .score_candidate_no_eos(&prompt_tokens, shared)
        .expect("score shared prefix without EOS");
    for (full, suffix, label) in [(full_a, suffix_a, "A"), (full_b, suffix_b, "B")] {
        let reconstructed = shared_logprob + suffix;
        assert!(
            (reconstructed - full).abs() < 2e-4,
            "no-EOS prefix plus EOS-inclusive suffix must reconstruct full score {label}: full={full} reconstructed={reconstructed}"
        );
    }

    // Exercise batch stabilization with LatticeRescorer's warm KV cache.
    for (full, candidate) in [(full_a, &cand_a), (full_b, &cand_b)] {
        let cached = shared_logprob
            + engine
                .score_candidate(&extended_prompt, &candidate[shared.len()..])
                .expect("score suffix with warm cache");
        assert!(
            (cached - full).abs() < 2e-4,
            "cached LCP score: full={full} cached={cached}"
        );
    }
}

#[test]
fn real_llama_preserves_cache_after_oversized_inputs() {
    let model = model_path();
    if !model.is_file() {
        eprintln!("SKIP real_llama_preserves_cache_after_oversized_inputs: missing model");
        return;
    }
    let _guard = lock_real_llama_test();
    let mut config = engine_config(model);
    config.n_ctx = 128;
    let mut engine = LlamaEngine::new(config).expect("open llama model");
    let prompt = PromptFormat::ZenzV3.render(PromptInput::new("きょうはいいてんきです", ""));
    let normal = engine.tokenize(&prompt).expect("tokenize normal prompt");
    assert!(normal.len() > 2);
    let warm = engine
        .verify_draft(&normal, &[], &[])
        .expect("warm KV cache");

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
fn real_llama_converts_and_rescores_kotoha_prompts_with_lfm2_hybrid_memory() {
    let dict = dict_path();
    let model = std::env::var_os("KOTOHA_TEST_LFM2")
        .map(PathBuf::from)
        .or_else(|| {
            let repo_models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/models");
            let model_names = [
                "kotoha-lfm2-350m-v1-Q4_K_M.gguf",
                "LFM2-350M-Q4_K_M.gguf",
                "gguf/LFM2-350M-Q4_K_M.gguf",
            ];
            [repo_models, dict.with_file_name("models")]
                .iter()
                .flat_map(|models| model_names.map(|name| models.join(name)))
                .find(|model| model.is_file())
        });
    let Some(model) = model.filter(|model| model.is_file() && dict.is_file()) else {
        eprintln!(
            "SKIP KotohaV1 LFM2 runtime: missing model or dictionary (set KOTOHA_TEST_LFM2/KOTOHA_TEST_KDICT)"
        );
        return;
    };
    let _guard = lock_real_llama_test();

    let model_name = model
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let is_finetuned = model_name.contains("kotoha");
    let format = PromptFormat::detect_from_path(&model);
    assert_eq!(format, PromptFormat::KotohaV1);
    let config = engine_config(model);
    let mut engine = LlamaEngine::new(config.clone()).expect("open LFM2 model");
    let dict = CompiledDict::open(&dict).expect("open compiled dictionary");
    let lexicon = CompiledDictLexicon(&dict);
    let input = PromptInput::new("きょうはいいてんきです", "昨日は雨だった。")
        .with_metadata("chat", "きょう=今日");
    let tokens = engine
        .tokenize_prompt(input, format)
        .expect("tokenize Kotoha prompt");
    let without_bos = engine
        .tokenize(&format.render(input))
        .expect("tokenize without BOS");
    assert_eq!(tokens[0], 1);
    assert_eq!(tokens[1..], without_bos);
    assert_eq!(
        engine.detokenize(&tokens).expect("read Kotoha prompt"),
        format.render(input)
    );

    let mut stops = vec![engine.eos_token()];
    for stop in format.stop_strings() {
        if let [token] = engine
            .tokenize(stop)
            .expect("tokenize stop marker")
            .as_slice()
        {
            stops.push(*token);
        }
    }
    let greedy_tokens = engine
        .generate_greedy(&tokens, completion_budget(input.reading), &stops)
        .expect("Kotoha greedy generation");
    let greedy = engine
        .detokenize(&greedy_tokens)
        .expect("detokenize greedy output");
    let end = format
        .stop_strings()
        .iter()
        .filter_map(|stop| greedy.find(stop))
        .min()
        .unwrap_or(greedy.len());

    let boosts = HistoryBoosts::from([(
        (input.reading.to_owned(), "今日も快晴です".to_owned()),
        -500,
    )]);
    let options = ConvertOptions {
        history_boosts: Some(&boosts),
        dynamic_entries: vec![DynamicEntry {
            reading: input.reading.to_owned(),
            surface: "今日も快晴です".to_owned(),
            lid: 0,
            rid: 0,
            cost: -2_000,
        }],
        ..ConvertOptions::default()
    };
    let conversion = SpeculativeConverter::new(&mut engine, &lexicon, format)
        .convert_with_metadata(input, format, &options)
        .expect("speculative Kotoha conversion");
    assert!(conversion.verify_calls > 0);
    assert!(
        format
            .stop_strings()
            .iter()
            .all(|stop| !conversion.surface.contains(stop)),
        "conversion leaked stop marker: {:?}",
        conversion.surface
    );
    if is_finetuned {
        assert_eq!(conversion.surface, greedy[..end]);
    } else {
        // Base LFM2 models are not trained for KotohaV1 delimiters and may be
        // rejected by output guards back to the lattice draft.
        assert!(!conversion.surface.is_empty());
    }
    drop(engine);

    let mut engine = LlamaEngine::new(config.clone()).expect("open LFM2 rescore model");
    let mut rescorer = LatticeRescorer::new(&mut engine, &lexicon, format);
    let result = rescorer
        .rescore_with_metadata(input, format, 12, &options)
        .expect("rescore top 12 candidates with LFM2");
    let hits = engine.prompt_snapshot_hits();
    assert!(hits > 0, "LFM2 rescoring must restore prompt snapshots");
    assert!(
        result
            .candidates
            .iter()
            .any(|candidate| candidate.surface == "今日も快晴です"
                && candidate.lattice_cost == -2500)
    );

    let mut oversized = vec![tokens[0]; 4096];
    oversized[1] = i32::from(tokens[1] == 0);
    assert!(matches!(
        engine.verify_draft(&oversized, &[], &[]),
        Err(NeuralError::Shim(-24))
    ));
    assert!(matches!(
        engine.score_candidate(&oversized, &[]),
        Err(NeuralError::Shim(-24))
    ));
    assert!(matches!(
        engine.generate_greedy(&oversized, 1, &[]),
        Err(NeuralError::Shim(-24))
    ));
    let verified = engine
        .verify_draft(&tokens, &greedy_tokens, &stops)
        .expect("verify draft with restored snapshot after oversized inputs");
    if is_finetuned {
        assert!(
            verified.matched_all,
            "verify mismatch: {verified:?} greedy_tokens={greedy_tokens:?}"
        );
    }
    assert_eq!(verified.cached_prefix_tokens as usize, tokens.len() - 1);
    assert_eq!(verified.evaluated_tokens as usize, greedy_tokens.len() + 1);
    assert_eq!(engine.prompt_snapshot_hits(), hits + 1);
    drop(engine);

    let mut max_logprob_delta = 0.0_f32;
    for candidate in &result.candidates {
        let mut cold = LlamaEngine::new(config.clone()).expect("open cold LFM2 model");
        let candidate_tokens = cold
            .tokenize_with_options(&candidate.surface, false, true)
            .expect("tokenize lattice candidate");
        let cold_logprob = cold
            .score_candidate(&tokens, &candidate_tokens)
            .expect("score lattice candidate without a cache");
        let delta = (candidate.neural_logprob - cold_logprob).abs();
        assert!(
            delta <= 1e-3,
            "LFM2 logprob delta for {:?}: {delta}",
            candidate.surface
        );
        max_logprob_delta = max_logprob_delta.max(delta);
    }
    println!(
        "BENCH LFM2 rescore_top12_ms={:.3} candidates={} snapshot_hits={hits} max_logprob_delta={max_logprob_delta:.9}",
        result.latency.as_secs_f64() * 1000.0,
        result.candidates.len(),
    );
}
