use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use kotoha_context::{AppDomain, HistoryDb};
use serde_json::json;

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

fn config_command(config_path: &Path, args: &[&str]) -> std::process::Output {
    let mut command = Command::new(binary());
    command
        .arg("config")
        .args(args)
        .env("KOTOHA_CONFIG_PATH", config_path);
    for key in [
        "KOTOHA_DICT_PATH",
        "KOTOHA_MODEL_PATH",
        "KOTOHA_HISTORY_DB",
        "KOTOHA_CLIPBOARD_RAG",
        "KOTOHA_NGL",
        "KOTOHA_THREADS",
        "KOTOHA_COMPOSITION_STYLE",
    ] {
        command.env_remove(key);
    }
    command.output().expect("run config command")
}

#[test]
fn convert_context_uses_configured_dictionaries() {
    let (root, dict) = compile_fixture();
    let config = root.join("config.json");
    let user_dict = root.join("personal.json");
    fs::write(
        &user_dict,
        json!([{"reading": "こじんじしょ", "surface": "個人登録テスト"}]).to_string(),
    )
    .unwrap();
    fs::write(&config, json!({"user_dict_path": user_dict}).to_string()).unwrap();
    let convert = |reading| {
        let output = Command::new(binary())
            .args(["convert", "--dict"])
            .arg(&dict)
            .args(["--use-context", "--", reading])
            .env("KOTOHA_CONFIG_PATH", &config)
            .env("XDG_CACHE_HOME", &root)
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output.stderr);
        String::from_utf8(output.stdout).unwrap()
    };
    for (reading, surface) in [
        ("=12*34", "=12*34"),
        ("どやこんが", "どやこんが"),
        ("じゃくしゃだんせい", "じゃくしゃだんせい"),
        ("おし", "おし"),
        ("sol", "sol"),
        ("こじんじしょ", "個人登録テスト"),
    ] {
        assert_eq!(convert(reading).trim_end(), surface);
    }
    assert_eq!(convert("なう").trim_end(), "なう");

    fs::write(
        &config,
        json!({
            "user_dict_path": user_dict,
            "enable_seiyuu_aliases": true,
            "enable_slang_conversions": true,
            "enable_otaku_correction": true,
            "enable_ai_model_aliases": true,
            "enable_convenience_conversions": true,
            "enable_datetime_candidates": true,
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(convert("=12*34").trim_end(), "408");
    assert!(convert("なう").starts_with("なう("));
    for (reading, surface) in [
        ("どやこんが", "水瀬いのり"),
        ("じゃくしゃだんせい", "弱者男性"),
        ("おし", "推し"),
        ("ふにゃおす", "ふにゃオス"),
        ("こじんじしょ", "個人登録テスト"),
    ] {
        assert_eq!(convert(reading).trim_end(), surface);
    }
    assert!(convert("るいずこぴぺ").starts_with("ルイズ！ルイズ！"));
    for (reading, family) in [("sol", "Sol"), ("opus", "Opus"), ("hydrogen", "Hydrogen")] {
        assert!(convert(reading).contains(family));
    }

    fs::write(
        &config,
        r#"{"enable_convenience_conversions":false,"enable_ai_model_aliases":false}"#,
    )
    .unwrap();
    assert_eq!(convert("=12*34").trim_end(), "=12*34");
    assert_eq!(convert("sol").trim_end(), "sol");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn config_commands_get_set_and_reset_roundtrip() {
    let root = test_dir("config");
    let config_path = root.join("config.json");

    let output = config_command(&config_path, &["path"]);
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).expect("utf8").trim(),
        config_path.to_string_lossy()
    );

    let output = config_command(&config_path, &["set", "max_candidates", "12"]);
    assert!(
        output.status.success(),
        "set failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(&config_path).expect("saved config")).expect("json");
    assert_eq!(saved["max_candidates"], 12);
    assert_eq!(saved["composition_style"], "live");

    let output = config_command(&config_path, &["get", "max_candidates"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).expect("utf8").trim(), "12");

    let output = config_command(&config_path, &["set", "max_candidates", "not-a-number"]);
    assert!(!output.status.success());

    let output = config_command(&config_path, &["reset"]);
    assert!(output.status.success());
    let output = config_command(&config_path, &["get", "max_candidates"]);
    assert_eq!(String::from_utf8(output.stdout).expect("utf8").trim(), "9");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn config_preset_mozc_and_mozkey_apply_mozc_compatible_defaults() {
    for preset in ["mozc", "mozkey"] {
        let root = test_dir(&format!("preset-{preset}"));
        let config_path = root.join("config.json");
        let output = config_command(&config_path, &["preset", preset]);
        assert!(
            output.status.success(),
            "preset failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(&config_path).expect("saved config")).expect("json");
        assert_eq!(saved["composition_style"], "mozc");
        assert_eq!(saved["auto_commit_on_sentence_end"], false);
        assert_eq!(saved["enable_history"], true);
        assert_eq!(saved["enable_auto_learning"], true);
        assert_eq!(saved["enable_predictions"], true);
        assert_eq!(saved["enable_typo_correction"], true);
        assert_eq!(saved["max_candidates"], 9);
        fs::remove_dir_all(root).expect("cleanup");
    }
}

#[test]
fn user_dict_commands_add_list_import_and_remove_entries() {
    let root = test_dir("user-dict");
    let path = root.join("nested").join("personal.json");
    let run = |args: &[&str]| {
        let output = Command::new(binary())
            .arg("user-dict")
            .arg("--path")
            .arg(&path)
            .args(args)
            .output()
            .expect("run user-dict");
        assert!(
            output.status.success(),
            "user-dict {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };

    run(&["add", "かなで", "奏", "--pos", "人名", "--comment", "test"]);
    assert!(path.is_file());
    let list = run(&["list"]);
    let entries: serde_json::Value = serde_json::from_slice(&list.stdout).expect("entries json");
    assert_eq!(entries[0]["reading"], "かなで");
    assert_eq!(entries[0]["surface"], "奏");
    assert_eq!(entries[0]["pos"], "人名");

    let mozc = root.join("mozc.tsv");
    fs::write(&mozc, "いのり\t祈り\t名詞\tcomment\n").expect("write mozc tsv");
    let mozc_arg = mozc.to_str().expect("utf8 path");
    let output = run(&["import-mozc", mozc_arg]);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).expect("summary json");
    assert_eq!(summary["imported"], 1);

    let mozkey = root.join("mozkey.tsv");
    fs::write(
        &mozkey,
        "v2\taccepted\tアライ\tnoun\t荒井\nv2\trejected\tアライ\tnoun\t新居\n",
    )
    .expect("write mozkey tsv");
    let mozkey_arg = mozkey.to_str().expect("utf8 path");
    let output = run(&["import-mozkey", mozkey_arg]);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).expect("summary json");
    assert_eq!(summary["imported"], 1);
    assert_eq!(summary["skipped"], 1);

    let list = run(&["list"]);
    let entries: serde_json::Value = serde_json::from_slice(&list.stdout).expect("entries json");
    assert_eq!(entries.as_array().expect("array").len(), 3);
    assert!(
        entries
            .as_array()
            .expect("array")
            .iter()
            .any(|entry| entry["reading"] == "アライ" && entry["surface"] == "荒井")
    );

    let output = run(&["remove", "かなで", "奏"]);
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).expect("summary json");
    assert_eq!(summary["removed"], true);
    assert_eq!(summary["entries"], 2);
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn user_dict_defaults_to_config_sibling_and_creates_parent() {
    let root = test_dir("user-dict-default");
    let config_path = root.join("nested").join("config.json");
    let output = Command::new(binary())
        .args(["user-dict", "add", "かなで", "奏"])
        .env("KOTOHA_CONFIG_PATH", &config_path)
        .output()
        .expect("run user-dict");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let path = root.join("nested").join("user_dict.json");
    let entries: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("default user dict")).expect("json");
    assert_eq!(entries[0]["reading"], "かなで");
    assert_eq!(entries[0]["surface"], "奏");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn import_mozkey_defaults_to_resolved_history_path_and_creates_parent() {
    let root = test_dir("import-mozkey-default");
    let tsv = root.join("history.tsv");
    fs::write(&tsv, "v2\taccepted\tカナエ\tnoun\t佳苗\n").expect("write tsv");
    let data_home = root.join("data-home");
    let output = Command::new(binary())
        .args(["import-mozkey", "--input"])
        .arg(&tsv)
        .env("XDG_DATA_HOME", &data_home)
        .env("LOCALAPPDATA", &data_home)
        .env("HOME", &root)
        .env_remove("KOTOHA_HISTORY_DB")
        .output()
        .expect("run import-mozkey");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let sqlite = if cfg!(target_os = "macos") {
        root.join("Library")
            .join("Application Support")
            .join("kotoha")
            .join("history.db")
    } else {
        data_home.join("kotoha").join("history.db")
    };
    assert!(sqlite.is_file());
    let db = HistoryDb::open(&sqlite).expect("open default history");
    assert_eq!(db.entry_count().expect("entry count"), 1);
    drop(db);
    fs::remove_dir_all(root).expect("cleanup");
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
fn convert_jsonl_nbest_emits_ranked_surfaces_with_compatible_top1() {
    let (root, kdict) = compile_fixture();
    let requests = "{\"input\":\"ショウショウ\"}\nbad json\n{\"input\":\"\"}\n";
    let batch = run_jsonl(&kdict, &["--nbest", "4"], requests);
    let single = run_jsonl(&kdict, &["--nbest", "1"], requests);
    assert_eq!(batch.len(), 3);
    assert_eq!(single[0], json!({"output": "省省"}));
    assert_eq!(batch[0]["output"], single[0]["output"]);
    let candidates = batch[0]["candidates"]
        .as_array()
        .expect("array of surfaces");
    assert_eq!(candidates.len(), 4);
    assert_eq!(candidates[0], batch[0]["output"]);
    for surface in ["省省", "省賞", "賞省", "賞賞"] {
        assert!(candidates.contains(&json!(surface)), "missing {surface}");
    }
    assert_eq!(batch[1]["output"], "");
    assert!(batch[1]["error"].is_string());
    assert_eq!(batch[2], json!({"output": "", "candidates": []}));
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn convert_accepts_prompt_format_values_and_rejects_unknown_formats() {
    let (root, kdict) = compile_fixture();
    for format in ["auto", "zenz-v3", "kotoha-v1"] {
        assert_eq!(
            run_jsonl(
                &kdict,
                &["--prompt-format", format],
                "{\"input\":\"キョウ\"}\n"
            ),
            [json!({"output": "今日"})]
        );
    }
    let invalid = Command::new(binary())
        .args(["convert", "--dict"])
        .arg(&kdict)
        .args(["--prompt-format", "unknown", "きょう"])
        .output()
        .expect("run convert");
    assert_eq!(invalid.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&invalid.stderr);
    assert!(stderr.contains("auto, zenz-v3, kotoha-v1"), "{stderr}");
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn import_mozkey_persists_accepted_rows_as_corrections() {
    let root = test_dir("import-mozkey");
    let tsv = root.join("history.tsv");
    let sqlite = root.join("history.sqlite3");
    fs::write(
        &tsv,
        concat!(
            "  # Mozkey history\n",
            "\n",
            "v2\taccepted\tカナエ\tnoun\t佳苗\tmanual\r\n",
            "v2\taccepted\tアライ\tnoun\t荒井\n",
            "v2\trejected\tカナエ\tnoun\t香苗\tguard\n",
            "v2\tblocked\tカナエ\tnoun\t叶え\n",
            "accepted\tナカノ\tunused\t中野\tmanual\n",
            "accepted\tミキ\tunused\t三木\n",
            "rejected\tミキ\tunused\t美紀\n",
            "blocked\tミキ\tunused\t幹\tguard\n",
            "ヤマダ\t山田\n",
            "テ\\tス\\nト\tA\\tB\\rC\\nD\\\\n\\q\\\n",
            "\t空の読み\n",
            "カラ\t\\n\\t\n",
            "malformed\n",
        ),
    )
    .expect("write mozkey dump");
    let output = Command::new(binary())
        .args(["import-mozkey", "--input"])
        .arg(&tsv)
        .arg("--history-db")
        .arg(&sqlite)
        .output()
        .expect("run import-mozkey");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout).expect("summary JSON");
    assert_eq!(summary, json!({"imported": 6, "skipped": 9}));

    let db = HistoryDb::open(&sqlite).expect("reopen history database");
    assert_eq!(db.entry_count().expect("entry count"), 6);
    for (reading, surface) in [
        ("かなえ", "佳苗"),
        ("あらい", "荒井"),
        ("なかの", "中野"),
        ("みき", "三木"),
        ("やまだ", "山田"),
        ("て\tす\nと", "A\tB\rC\nD\\n\\q\\"),
    ] {
        let hits = db
            .query_for_reading(reading, "", AppDomain::General, 4)
            .expect("history lookup");
        assert_eq!(hits.matches.len(), 1, "{reading}");
        assert_eq!(hits.matches[0].surface, surface);
        assert_eq!(
            db.correction_count(reading, surface)
                .expect("correction count"),
            1
        );
        assert_eq!(
            db.correction_events(reading, surface)
                .expect("correction events"),
            1
        );
    }
    drop(db);
    fs::remove_dir_all(root).expect("cleanup");
}

#[test]
fn live_prints_each_keystroke_and_final_conversion() {
    let (root, kdict) = compile_fixture();
    let output = Command::new(binary())
        .args([
            "live",
            "--dict",
            kdict.to_str().expect("utf8 path"),
            "kyouha",
        ])
        .output()
        .expect("run live");
    assert!(
        output.status.success(),
        "live failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert_eq!(stdout.lines().count(), 6);
    assert!(stdout.lines().all(|line| line.contains("elapsed_us=")));
    assert!(
        stdout
            .lines()
            .last()
            .expect("last line")
            .contains("display=今日は"),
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

#[cfg(feature = "neural")]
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

#[test]
fn alternative_search_requires_speculative_mode_with_a_model() {
    for incompatible in [&[][..], &["--mode", "rescore", "--model", "unused.gguf"]] {
        let output = Command::new(binary())
            .args(["convert", "--dict", "unused.kdict", "--search-alternatives"])
            .args(incompatible)
            .arg("キョウ")
            .output()
            .expect("run convert");
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--search-alternatives requires speculative mode and --model"),
            "{stderr}"
        );
    }
}

#[test]
fn convert_rejects_invalid_lattice_weight_values() {
    let (root, kdict) = compile_fixture();
    for value in ["nan", "inf", "-inf", "-0.5", "NaN", "Infinity"] {
        let output = Command::new(binary())
            .args([
                "convert",
                "--dict",
                kdict.to_str().expect("utf8 path"),
                "--lattice-weight",
                value,
                "キョウ",
            ])
            .output()
            .expect("run convert");
        assert!(
            !output.status.success(),
            "--lattice-weight {value} unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        // `-inf` never reaches the value parser because clap rejects it as an
        // unknown flag-like argument first; either way the CLI exits non-zero
        // with a clean error instead of accepting a nonsense weight.
        assert!(
            stderr.contains("lattice weight")
                || stderr.contains("invalid value")
                || stderr.contains("unexpected argument"),
            "--lattice-weight {value} stderr: {stderr}"
        );
    }
    for value in ["0", "0.0", "0.35", "1e2"] {
        let output = Command::new(binary())
            .args([
                "convert",
                "--dict",
                kdict.to_str().expect("utf8 path"),
                "--lattice-weight",
                value,
                "キョウ",
            ])
            .output()
            .expect("run convert");
        assert!(
            output.status.success(),
            "--lattice-weight {value} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    fs::remove_dir_all(root).expect("cleanup");
}

#[cfg(feature = "neural")]
#[test]
fn convert_hybrid_mode_accepts_lattice_weight_on_cpu() {
    let model = std::env::var_os("KOTOHA_TEST_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/lib/mozkey-ibg/models/zenz-v3.2-small-Q5_K_M.gguf"));
    if !model.is_file() {
        eprintln!("SKIP convert_hybrid_mode_accepts_lattice_weight_on_cpu: missing model");
        return;
    }
    let (root, kdict) = compile_fixture();
    let output = Command::new(binary())
        .args([
            "convert",
            "--dict",
            kdict.to_str().expect("utf8 path"),
            "--model",
            model.to_str().expect("utf8 path"),
            "--mode",
            "hybrid",
            "--lattice-weight",
            "0.35",
            "--ngl",
            "0",
            "--threads",
            "2",
            "キョウ",
        ])
        .output()
        .expect("run hybrid convert");
    assert!(
        output.status.success(),
        "hybrid convert failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).expect("utf8").trim(),
        "今日"
    );
    fs::remove_dir_all(root).expect("cleanup");
}
