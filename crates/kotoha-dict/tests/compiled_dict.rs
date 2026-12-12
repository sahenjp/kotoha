use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kotoha_dict::{CompiledDict, InputEntry, compile_from_entries, compile_mozc_dir};

fn fixture_bytes(entries: &[InputEntry]) -> Vec<u8> {
    let pos_size = 4;
    let connection: Vec<i16> = (0..pos_size * pos_size)
        .map(|index| (index * 10) as i16)
        .collect();
    let boundary_prefix = vec![100, 101, 102, 103];
    let boundary_suffix = vec![200, 201, 202, 203];
    let mut segmenter = vec![true; pos_size * pos_size];
    segmenter[pos_size + 2] = false;
    compile_from_entries(
        entries,
        pos_size,
        &connection,
        &boundary_prefix,
        &boundary_suffix,
        &segmenter,
    )
    .expect("fixture compiles")
}

fn fixture_entries() -> Vec<InputEntry> {
    vec![
        InputEntry::new("きょう", "今日", 1, 1, 500),
        InputEntry::new("きょう", "京", 1, 2, 300),
        InputEntry::new("きょ", "許", 1, 1, 100),
        InputEntry::new("きょうか", "強化", 2, 1, 200),
        InputEntry::new("き", "木", 1, 1, 50),
        InputEntry::new("かんじ", "漢字", 1, 1, 400),
    ]
}

#[test]
fn prefix_search_reports_utf8_byte_ends_and_cost_sorted_entries() {
    let dict = CompiledDict::from_bytes(fixture_bytes(&fixture_entries())).unwrap();
    let reading = "きょうかい";
    let mut matches = Vec::new();
    dict.for_each_prefix_match(reading, |byte_end, entry| {
        assert!(reading.is_char_boundary(byte_end));
        matches.push((byte_end, entry.surface.to_string(), entry.cost));
    });

    assert_eq!(
        matches,
        vec![
            (3, "木".to_string(), 50),
            (6, "許".to_string(), 100),
            (9, "京".to_string(), 300),
            (9, "今日".to_string(), 500),
            (12, "強化".to_string(), 200),
        ]
    );
}

#[test]
fn exact_lookup_is_cost_sorted_and_does_not_overmatch_multibyte_readings() {
    let dict = CompiledDict::from_bytes(fixture_bytes(&fixture_entries())).unwrap();
    let exact: Vec<_> = dict
        .exact_lookup("きょう")
        .iter()
        .map(|entry| (entry.surface, entry.cost, entry.lid, entry.rid))
        .collect();
    assert_eq!(exact, vec![("京", 300, 1, 2), ("今日", 500, 1, 1)]);
    assert!(
        dict.exact_lookup("きょ")
            .iter()
            .any(|entry| entry.surface == "許")
    );
    assert!(
        !dict
            .exact_lookup("きょ")
            .iter()
            .any(|entry| entry.surface == "京")
    );
    assert!(dict.exact_lookup("きょうかい").is_empty());
}

#[test]
fn connection_boundary_and_segmenter_use_row_major_pos_indexes() {
    let dict = CompiledDict::from_bytes(fixture_bytes(&fixture_entries())).unwrap();
    assert_eq!(dict.pos_size(), 4);
    assert_eq!(dict.entry_count(), 6);
    assert_eq!(dict.connection_cost(2, 1), 90);
    assert_eq!(dict.connection_cost(1, 2), 60);
    assert_eq!(dict.boundary_prefix_cost(1), 101);
    assert_eq!(dict.boundary_suffix_cost(2), 202);
    assert!(!dict.is_segment_boundary(1, 2));
    assert!(dict.is_segment_boundary(2, 1));
}

#[test]
fn non_utf8_surface_blob_is_rejected_at_open() {
    let mut bytes = fixture_bytes(&fixture_entries());
    let surface = "今日".as_bytes();
    let position = bytes
        .windows(surface.len())
        .position(|window| window == surface)
        .expect("fixture contains a surface blob");
    bytes[position + 1] = 0xff;
    assert!(CompiledDict::from_bytes(bytes).is_err());
}

#[test]
fn corrupted_truncated_and_mutated_headers_are_rejected_without_panics() {
    let bytes = fixture_bytes(&fixture_entries());
    for len in 0..bytes.len().min(512) {
        assert!(
            CompiledDict::from_bytes(bytes[..len].to_vec()).is_err(),
            "truncated length {len} must be rejected"
        );
    }

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xff;
    assert!(CompiledDict::from_bytes(bad_magic).is_err());

    let mut bad_version = bytes.clone();
    bad_version[8] = 99;
    assert!(CompiledDict::from_bytes(bad_version).is_err());

    let mut bad_total_len = bytes.clone();
    bad_total_len[160] = bad_total_len[160].wrapping_add(1);
    assert!(CompiledDict::from_bytes(bad_total_len).is_err());

    let mut bad_section_len = bytes;
    bad_section_len[72] = bad_section_len[72].wrapping_add(1);
    assert!(CompiledDict::from_bytes(bad_section_len).is_err());
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "kotoha_dict_{name}_{}_{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn compile_mozc_dir_merges_overlays_and_compiles_rules() {
    let temp = TempDir::new("overlay");
    let mozc = temp.0.join("mozc");
    fs::create_dir_all(&mozc).unwrap();
    fs::write(
        mozc.join("id.def"),
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 助詞,格助詞,*,*,*,*,*\n",
    )
    .unwrap();
    fs::write(
        mozc.join("connection_single_column.txt"),
        "3\n0\n1\n2\n3\n4\n5\n6\n7\n8\n",
    )
    .unwrap();
    fs::write(
        mozc.join("boundary.def"),
        "PREFIX 名詞, 10\nSUFFIX 名詞, 30\nSUFFIX 助詞, 20\n",
    )
    .unwrap();
    fs::write(mozc.join("segmenter.def"), "名詞 助詞 false\n* * true\n").unwrap();
    fs::write(mozc.join("dictionary00.txt"), "きょう\t1\t1\t100\t今日\n").unwrap();

    let overlay = temp.0.join("overlay.tsv");
    fs::write(&overlay, "きょう\t京\t50\nめいろ\t迷路\t10\t1\t2\n").unwrap();
    let out = temp.0.join("test.kdict");
    let stats = compile_mozc_dir(&mozc, &out, &[overlay.as_path()]).unwrap();
    assert_eq!(stats.entry_count, 3);
    assert_eq!(stats.unique_readings, 2);
    assert_eq!(stats.pos_size, 3);

    let dict = CompiledDict::open(&out).unwrap();
    let surfaces: Vec<_> = dict
        .exact_lookup("きょう")
        .iter()
        .map(|entry| (entry.surface, entry.cost))
        .collect();
    assert_eq!(surfaces, vec![("京", 50), ("今日", 100)]);
    let maze = dict.exact_lookup("めいろ");
    assert_eq!(maze.len(), 1);
    assert_eq!((maze[0].lid, maze[0].rid), (1, 2));
    assert_eq!(dict.connection_cost(1, 2), 5);
    assert_eq!(dict.boundary_prefix_cost(1), 10);
    assert_eq!(dict.boundary_suffix_cost(1), 30);
    assert_eq!(dict.boundary_suffix_cost(2), 20);
    assert!(!dict.is_segment_boundary(1, 2));
    assert!(dict.is_segment_boundary(2, 1));
}

#[test]
fn invalid_surface_offsets_skip_only_the_bad_record() {
    let original = fixture_bytes(&[
        InputEntry::new("あ", "阿", 1, 1, 10),
        InputEntry::new("あ", "亜", 1, 1, 20),
    ]);
    let offset = u64::from_le_bytes(original[64..72].try_into().unwrap()) as usize;
    for invalid in [1u32, u32::MAX] {
        let mut bytes = original.clone();
        bytes[offset..offset + 4].copy_from_slice(&invalid.to_le_bytes());
        let dict = CompiledDict::from_bytes(bytes).unwrap();
        let matches = dict.exact_lookup("あ");
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].surface, "亜");
    }
}
