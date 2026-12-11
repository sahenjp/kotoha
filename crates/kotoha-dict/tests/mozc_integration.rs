use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use kotoha_dict::{CompiledDict, compile_mozc_dir};

fn mozc_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("KOTOHA_MOZC_DIR") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/mozc_oss")
}

struct TempKdict {
    path: PathBuf,
}

impl TempKdict {
    fn new() -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/kotoha-dict-tests");
        fs::create_dir_all(&dir).expect("create kotoha-dict test output directory");
        Self {
            path: dir.join(format!("mozc_integration_{}.kdict", std::process::id())),
        }
    }
}

impl Drop for TempKdict {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[test]
fn precompiled_mozc_open_and_lookup_benchmark() {
    let Some(path) = std::env::var_os("KOTOHA_TEST_KDICT").map(PathBuf::from) else {
        eprintln!("skipping precompiled Mozc benchmark: KOTOHA_TEST_KDICT is not set");
        return;
    };
    if !path.exists() {
        eprintln!(
            "skipping precompiled Mozc benchmark: {} does not exist",
            path.display()
        );
        return;
    }

    let first_open_start = Instant::now();
    let dict = CompiledDict::open(&path).expect("open precompiled dictionary");
    let first_open_elapsed = first_open_start.elapsed();
    println!(
        "PRECOMPILED_MOZC_OPEN first_open_us={:.3}",
        first_open_elapsed.as_secs_f64() * 1_000_000.0
    );

    let cold_lookup_start = Instant::now();
    let cold_entries = dict.exact_lookup("きょう").len();
    let cold_lookup_elapsed = cold_lookup_start.elapsed();
    println!(
        "PRECOMPILED_MOZC_COLD_LOOKUP entries={} first_lookup_us={:.3}",
        cold_entries,
        cold_lookup_elapsed.as_secs_f64() * 1_000_000.0
    );

    const OPEN_ITERATIONS: usize = 100;
    let repeated_open_start = Instant::now();
    for _ in 0..OPEN_ITERATIONS {
        let opened = CompiledDict::open(&path).expect("reopen precompiled dictionary");
        black_box(opened.entry_count());
    }
    println!(
        "PRECOMPILED_MOZC_OPEN_AVG iterations={} avg_open_us={:.3}",
        OPEN_ITERATIONS,
        repeated_open_start.elapsed().as_secs_f64() * 1_000_000.0 / OPEN_ITERATIONS as f64
    );

    const LOOKUP_ITERATIONS: usize = 10_000;
    for reading in ["きょう", "かんじ", "へんかん"] {
        let lookup_start = Instant::now();
        let mut total_entries = 0_usize;
        for _ in 0..LOOKUP_ITERATIONS {
            total_entries += black_box(dict.exact_lookup(black_box(reading))).len();
        }
        println!(
            "PRECOMPILED_MOZC_EXACT_LOOKUP reading={} iterations={} total_entries={} avg_ns={:.3}",
            reading,
            LOOKUP_ITERATIONS,
            black_box(total_entries),
            lookup_start.elapsed().as_secs_f64() * 1_000_000_000.0 / LOOKUP_ITERATIONS as f64
        );
    }

    assert!(dict.entry_count() >= 1_000_000);
    assert_eq!(dict.pos_size(), 2672);
    assert!(
        dict.exact_lookup("きょう")
            .iter()
            .any(|entry| entry.surface == "今日")
    );
    assert_eq!(dict.connection_cost(1851, 1851), 1202);
}

#[test]
fn real_mozc_compile_and_lookup_benchmark() {
    let mozc_dir = mozc_dir();
    if !mozc_dir.exists() {
        eprintln!(
            "skipping real Mozc benchmark: {} does not exist",
            mozc_dir.display()
        );
        return;
    }

    let temp_out = TempKdict::new();
    let out_path = temp_out.path.as_path();
    println!("REAL_MOZC_OUTPUT_PATH {}", out_path.display());

    let compile_start = Instant::now();
    let stats = compile_mozc_dir(&mozc_dir, out_path, &[]).expect("compile real Mozc dictionary");
    let compile_elapsed = compile_start.elapsed();
    println!(
        "REAL_MOZC_COMPILE entry_count={} unique_readings={} pos_size={} trie_nodes={} file_bytes={} compile_ms={:.3}",
        stats.entry_count,
        stats.unique_readings,
        stats.pos_size,
        stats.trie_nodes,
        stats.file_bytes,
        compile_elapsed.as_secs_f64() * 1_000.0
    );

    let first_open_start = Instant::now();
    let dict = CompiledDict::open(out_path).expect("open compiled dictionary");
    let first_open_elapsed = first_open_start.elapsed();
    println!(
        "REAL_MOZC_MMAP_OPEN first_open_us={:.3}",
        first_open_elapsed.as_secs_f64() * 1_000_000.0
    );

    const OPEN_ITERATIONS: usize = 200;
    let repeated_open_start = Instant::now();
    for _ in 0..OPEN_ITERATIONS {
        let opened = CompiledDict::open(out_path).expect("reopen compiled dictionary");
        black_box(opened.entry_count());
    }
    let repeated_open_elapsed = repeated_open_start.elapsed();
    println!(
        "REAL_MOZC_MMAP_OPEN_AVG iterations={} avg_open_us={:.3}",
        OPEN_ITERATIONS,
        repeated_open_elapsed.as_secs_f64() * 1_000_000.0 / OPEN_ITERATIONS as f64
    );

    const LOOKUP_ITERATIONS: usize = 10_000;
    for reading in ["きょう", "かんじ", "へんかん"] {
        for entry in dict.exact_lookup(reading) {
            black_box(entry);
        }
        let lookup_start = Instant::now();
        let mut total_entries = 0_usize;
        for _ in 0..LOOKUP_ITERATIONS {
            total_entries += black_box(dict.exact_lookup(black_box(reading))).len();
        }
        let elapsed = lookup_start.elapsed();
        println!(
            "REAL_MOZC_EXACT_LOOKUP reading={} iterations={} total_entries={} avg_ns={:.3}",
            reading,
            LOOKUP_ITERATIONS,
            black_box(total_entries),
            elapsed.as_secs_f64() * 1_000_000_000.0 / LOOKUP_ITERATIONS as f64
        );
    }

    let long_reading = "きしゃのきしゃがきしゃできしゃした";
    let prefix_start = Instant::now();
    let mut total_prefix_entries = 0_usize;
    for _ in 0..LOOKUP_ITERATIONS {
        dict.for_each_prefix_match(black_box(long_reading), |byte_end, entry| {
            black_box((byte_end, entry));
            total_prefix_entries += 1;
        });
    }
    let prefix_elapsed = prefix_start.elapsed();
    println!(
        "REAL_MOZC_PREFIX_SCAN reading={} iterations={} total_entries={} avg_ns={:.3}",
        long_reading,
        LOOKUP_ITERATIONS,
        black_box(total_prefix_entries),
        prefix_elapsed.as_secs_f64() * 1_000_000_000.0 / LOOKUP_ITERATIONS as f64
    );

    assert!(stats.entry_count >= 1_000_000);
    assert_eq!(stats.pos_size, 2672);
    assert_eq!(dict.entry_count(), stats.entry_count);
    assert!(
        dict.exact_lookup("きょう")
            .iter()
            .any(|entry| entry.surface == "今日")
    );
    assert_eq!(dict.connection_cost(1851, 1851), 1202);
    assert_eq!(dict.connection_cost(1920, 1851), 914);
    assert_eq!(dict.connection_cost(1, 1851), 985);
    assert_eq!(dict.connection_cost(1851, 1), 6141);
    assert_eq!(dict.boundary_prefix_cost(1851), 0);
    assert_eq!(dict.boundary_suffix_cost(1851), 300);
    assert_eq!(dict.boundary_suffix_cost(1), 549);
    assert!(dict.is_segment_boundary(1851, 1851));
    assert!(dict.is_segment_boundary(2046, 2044));
    assert!(!dict.is_segment_boundary(2044, 2046));
    assert!(!dict.is_segment_boundary(2046, 2046));

    drop(dict);
}
