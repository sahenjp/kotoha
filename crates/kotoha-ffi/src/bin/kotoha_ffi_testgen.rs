use std::env;
use std::error::Error;
use std::fs;

use kotoha_dict::{InputEntry, compile_from_entries};

fn main() -> Result<(), Box<dyn Error>> {
    let Some(out) = env::args_os().nth(1) else {
        return Err("usage: kotoha_ffi_testgen OUT.kdict".into());
    };
    let entries = vec![
        InputEntry::new("きょう", "今日", 1, 1, 100),
        InputEntry::new("きょう", "京", 1, 1, 200),
        InputEntry::new("きょう", "教", 1, 1, 300),
        InputEntry::new("は", "は", 2, 2, 0),
        InputEntry::new("あめ", "雨", 3, 3, 0),
        InputEntry::new("あめ", "飴", 3, 3, 100),
    ];
    let pos_size = 4;
    let connection = vec![0; pos_size * pos_size];
    let boundary = vec![0; pos_size];
    let segmenter = vec![true; pos_size * pos_size];
    let bytes = compile_from_entries(
        &entries,
        pos_size,
        &connection,
        &boundary,
        &boundary,
        &segmenter,
    )?;
    fs::write(out, bytes)?;
    Ok(())
}
