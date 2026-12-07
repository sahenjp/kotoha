use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_kotoha-cli")
}

fn test_dir(name: &str) -> PathBuf {
    let unique = format!(
        "kotoha-cli-test-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    );
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp")
        .join(unique);
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

fn write_synthetic_mozc(dir: &Path) {
    fs::write(
        dir.join("id.def"),
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n",
    )
    .expect("write id.def");
    fs::write(dir.join("connection_single_column.txt"), "2\n0\n0\n0\n0\n").expect("write matrix");
    fs::write(dir.join("boundary.def"), "").expect("write boundary");
    fs::write(dir.join("segmenter.def"), "").expect("write segmenter");
    fs::write(
        dir.join("dictionary00.txt"),
        concat!(
            "きょう\t1\t1\t100\t今日\n",
            "は\t1\t1\t100\tは\n",
            "いい\t1\t1\t100\tいい\n",
            "てんき\t1\t1\t100\t天気\n",
            "です\t1\t1\t100\tです\n",
            "しょう\t1\t1\t90\t省\n",
            "しょう\t1\t1\t100\t賞\n",
        ),
    )
    .expect("write dictionary");
}

fn compile_fixture() -> (PathBuf, PathBuf) {
    let root = test_dir("fixture");
    let mozc = root.join("mozc");
    fs::create_dir_all(&mozc).expect("create mozc dir");
    write_synthetic_mozc(&mozc);
    let kdict = root.join("test.kdict");
    let output = Command::new(binary())
        .args([
            "compile",
            "--mozc-dir",
            mozc.to_str().expect("utf8 path"),
            "--out",
            kdict.to_str().expect("utf8 path"),
            "--json",
        ])
        .output()
        .expect("run compile");
    assert!(
        output.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stats: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("compile emits json");
    assert_eq!(stats["entry_count"], 7);
    assert_eq!(stats["unique_readings"], 6);
    assert!(stats["file_bytes"].as_u64().expect("bytes") > 0);
    (root, kdict)
}

#[test]
fn compile_builds_tiny_synthetic_dictionary() {
    let (root, kdict) = compile_fixture();
    assert!(kdict.is_file());
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_jsonl_roundtrip_normalizes_katakana_and_exits_on_eof() {
    let (root, kdict) = compile_fixture();
    let mut child = Command::new(binary())
        .args([
            "convert",
            "--jsonl",
            "--dict",
            kdict.to_str().expect("utf8 path"),
            "--use-history",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn convert");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(
            concat!(
                "{\"input\":\"キョウハイイテンキデス\"}\n",
                "{\"input\":\"キョウ\",\"history\":[{\"reading\":\"キョウ\",\"surface\":\"今日\"}],\"app_domain\":\"chat\"}\n",
                "{\"input\":\"ショウ\"}\n",
                "{\"input\":\"ショウ\",\"history\":[{\"reading\":\"ショウ\",\"surface\":\"賞\"}]}\n"
            )
            .as_bytes(),
        )
        .expect("write requests");
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait convert");
    assert!(
        output.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<_> = output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<serde_json::Value>(line).expect("json response"))
        .collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["output"], "今日はいい天気です");
    assert_eq!(lines[1]["output"], "今日");
    assert_eq!(lines[2]["output"], "省");
    assert_eq!(lines[3]["output"], "賞");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_single_shot_and_nbest_print_candidates() {
    let (root, kdict) = compile_fixture();
    let output = Command::new(binary())
        .args([
            "convert",
            "--dict",
            kdict.to_str().expect("utf8 path"),
            "--nbest",
            "2",
            "キョウ",
        ])
        .output()
        .expect("run convert");
    assert!(
        output.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(stdout.contains("今日"), "stdout: {stdout}");
    assert!(stdout.contains("cost="), "stdout: {stdout}");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn live_prints_each_keystroke_and_final_conversion() {
    let (root, kdict) = compile_fixture();
    let output = Command::new(binary())
        .args(["live", "--dict", kdict.to_str().expect("utf8 path"), "kyou"])
        .output()
        .expect("run live");
    assert!(
        output.status.success(),
        "live failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert_eq!(stdout.lines().count(), 4);
    assert!(stdout.lines().all(|line| line.contains("elapsed_us=")));
    assert!(
        stdout
            .lines()
            .last()
            .expect("last line")
            .contains("display=今日"),
        "stdout: {stdout}"
    );
    fs::remove_dir_all(root).expect("cleanup");
}

fn write_context_mozc(dir: &Path) {
    fs::write(
        dir.join("id.def"),
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n",
    )
    .expect("write id.def");
    fs::write(dir.join("connection_single_column.txt"), "2\n0\n0\n0\n0\n").expect("write matrix");
    fs::write(dir.join("boundary.def"), "").expect("write boundary");
    fs::write(dir.join("segmenter.def"), "").expect("write segmenter");
    fs::write(
        dir.join("dictionary00.txt"),
        concat!(
            // A competing homophone: only history can pull `かなえ` to `佳苗`.
            "かなえ\t1\t1\t3000\t香苗\n",
            "さん\t1\t1\t100\tさん\n",
            "に\t1\t1\t100\tに\n",
            "で\t1\t1\t100\tで\n",
            "を\t1\t1\t100\tを\n",
            "よろしく\t1\t1\t100\tよろしく\n",
            "おつたえ\t1\t1\t300\tお伝え\n",
            "ください\t1\t1\t100\tください\n",
            "ゆめ\t1\t1\t100\t夢\n",
            "かなえる\t1\t1\t300\t叶える\n",
        ),
    )
    .expect("write dictionary");
}

fn compile_context_fixture() -> (PathBuf, PathBuf) {
    let root = test_dir("context-fixture");
    let mozc = root.join("mozc");
    fs::create_dir_all(&mozc).expect("create mozc dir");
    write_context_mozc(&mozc);
    let kdict = root.join("context.kdict");
    let output = Command::new(binary())
        .args([
            "compile",
            "--mozc-dir",
            mozc.to_str().expect("utf8 path"),
            "--out",
            kdict.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run compile");
    assert!(
        output.status.success(),
        "compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    (root, kdict)
}

fn run_jsonl(kdict: &Path, extra: &[&str], requests: &str) -> Vec<serde_json::Value> {
    let mut child = Command::new(binary())
        .args([
            "convert",
            "--jsonl",
            "--dict",
            kdict.to_str().expect("utf8 path"),
        ])
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn convert");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(requests.as_bytes())
        .expect("write requests");
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait convert");
    assert!(
        output.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<serde_json::Value>(line).expect("json response"))
        .collect()
}

#[test]
fn convert_use_context_retains_remembered_history_over_the_dictionary() {
    let (root, kdict) = compile_context_fixture();
    let requests = concat!(
        "{\"input\":\"カナエサンニヨロシクオツタエクダサイ\",",
        "\"context\":\"お世話になった\",",
        "\"history\":[{\"reading\":\"カナエ\",\"surface\":\"佳苗\"}],",
        "\"app_domain\":\"generic\"}\n"
    );

    let cold = run_jsonl(&kdict, &[], requests);
    assert_eq!(cold[0]["output"], "香苗さんによろしくお伝えください");

    let warm = run_jsonl(&kdict, &["--use-context"], requests);
    assert_eq!(warm[0]["output"], "佳苗さんによろしくお伝えください");
    assert!(warm[0].get("error").is_none(), "{:?}", warm[0]);

    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_use_context_never_applies_a_suppressed_history_match() {
    let (root, kdict) = compile_context_fixture();
    let requests = concat!(
        "{\"input\":\"ユメヲカナエル\",",
        "\"context\":\"いつか必ず\",",
        "\"history\":[{\"reading\":\"カナエ\",\"surface\":\"佳苗\"}],",
        "\"app_domain\":\"generic\"}\n"
    );
    let warm = run_jsonl(&kdict, &["--use-context"], requests);
    assert_eq!(warm[0]["output"], "夢を叶える");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_use_context_applies_domain_entries_only_inside_the_domain() {
    let (root, kdict) = compile_context_fixture();
    let requests = concat!(
        "{\"input\":\"ギットデ\",\"context\":\"\",\"app_domain\":\"code\"}\n",
        "{\"input\":\"ギットデ\",\"context\":\"\",\"app_domain\":\"generic\"}\n"
    );
    let warm = run_jsonl(&kdict, &["--use-context"], requests);
    assert_eq!(warm[0]["output"], "Gitで");
    assert_eq!(warm[1]["output"], "ぎっとで");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_rejects_neural_modes_without_a_model() {
    let (root, kdict) = compile_context_fixture();
    let output = Command::new(binary())
        .args([
            "convert",
            "--jsonl",
            "--dict",
            kdict.to_str().expect("utf8 path"),
            "--mode",
            "speculative",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("run convert");
    assert!(!output.status.success(), "expected a startup failure");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--model"), "stderr: {stderr}");
    fs::remove_dir_all(root).expect("cleanup");
}
