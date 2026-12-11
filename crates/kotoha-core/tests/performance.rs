use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use kotoha_core::{
    ConvertOptions, EmbeddingPredictor, Lattice, Lexicon, generate_kana_typo_candidates,
};
use kotoha_dict::CompiledDict;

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

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (percentile / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn measure_us(mut iterations: usize, mut f: impl FnMut()) -> Vec<f64> {
    let mut samples = Vec::with_capacity(iterations);
    while iterations > 0 {
        iterations -= 1;
        let started = Instant::now();
        f();
        samples.push(started.elapsed().as_secs_f64() * 1_000_000.0);
    }
    samples.sort_by(f64::total_cmp);
    samples
}

#[test]
fn real_dictionary_lattice_embedding_and_typo_latencies() {
    let Some(path) = std::env::var_os("KOTOHA_TEST_KDICT").map(PathBuf::from) else {
        eprintln!("skipping real dictionary performance test: KOTOHA_TEST_KDICT is not set");
        return;
    };
    if !path.exists() {
        eprintln!(
            "skipping real dictionary performance test: {} does not exist",
            path.display()
        );
        return;
    }

    let open_started = Instant::now();
    let dict = CompiledDict::open(&path).expect("open real dictionary");
    let open_elapsed = open_started.elapsed().as_secs_f64() * 1_000_000.0;
    let lexicon = DictLexicon(&dict);
    let readings = [
        "きょうはいいてんきですね",
        "わたしはしごとにいきます",
        "あしたのかいぎのじかんをおしえてください",
        "えらーがはっせいしたのでしゅうせいします",
    ];
    let first_convert_started = Instant::now();
    black_box(Lattice.convert_nbest(
        black_box(&lexicon),
        black_box(readings[0]),
        1,
        ConvertOptions::default(),
    ));
    println!(
        "REAL_LATTICE_COLD open_us={:.3} first_convert_us={:.3}",
        open_elapsed,
        first_convert_started.elapsed().as_secs_f64() * 1_000_000.0
    );
    for reading in readings {
        black_box(Lattice.convert_nbest(
            black_box(&lexicon),
            black_box(reading),
            1,
            ConvertOptions::default(),
        ));
    }
    let mut lattice_samples = Vec::new();
    let mut per_reading = Vec::new();
    for reading in readings {
        let mut samples = Vec::new();
        for _ in 0..250 {
            let started = Instant::now();
            black_box(Lattice.convert_nbest(
                black_box(&lexicon),
                black_box(reading),
                1,
                ConvertOptions::default(),
            ));
            let elapsed = started.elapsed().as_secs_f64() * 1_000_000.0;
            samples.push(elapsed);
            lattice_samples.push(elapsed);
        }
        samples.sort_by(f64::total_cmp);
        per_reading.push((reading, samples));
    }
    lattice_samples.sort_by(f64::total_cmp);
    println!(
        "REAL_LATTICE_CONVERT samples={} p50_us={:.3} p95_us={:.3}",
        lattice_samples.len(),
        percentile(&lattice_samples, 50.0),
        percentile(&lattice_samples, 95.0)
    );
    for (reading, samples) in per_reading {
        println!(
            "REAL_LATTICE_SENTENCE reading={} chars={} p50_us={:.3} p95_us={:.3}",
            reading,
            reading.chars().count(),
            percentile(&samples, 50.0),
            percentile(&samples, 95.0)
        );
    }

    let predictor = EmbeddingPredictor::new();
    for _ in 0..20 {
        black_box(predictor.predict("お世話になって", "", "", 8));
    }
    let embedding_samples = measure_us(1_000, || {
        black_box(predictor.predict(black_box("お世話になって"), "", "", 8));
    });
    println!(
        "REAL_EMBEDDING_PREDICT samples={} p50_us={:.3} p95_us={:.3}",
        embedding_samples.len(),
        percentile(&embedding_samples, 50.0),
        percentile(&embedding_samples, 95.0)
    );

    for _ in 0..20 {
        black_box(generate_kana_typo_candidates(&lexicon, "やぱり", 4));
    }
    let typo_samples = measure_us(300, || {
        black_box(generate_kana_typo_candidates(
            black_box(&lexicon),
            black_box("やぱり"),
            4,
        ));
    });
    println!(
        "REAL_TYPO_CANDIDATES samples={} p50_us={:.3} p95_us={:.3}",
        typo_samples.len(),
        percentile(&typo_samples, 50.0),
        percentile(&typo_samples, 95.0)
    );

    assert!(
        percentile(&lattice_samples, 50.0) < 250.0,
        "lattice p50 regression: {:.3} us",
        percentile(&lattice_samples, 50.0)
    );
    assert!(
        percentile(&embedding_samples, 50.0) < 100.0,
        "embedding p50 regression: {:.3} us",
        percentile(&embedding_samples, 50.0)
    );
}
