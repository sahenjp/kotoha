//! Editable personal dictionary in JSON, with Mozc TSV import and export.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use kotoha_core::DynamicEntry;
use serde::{Deserialize, Serialize};

use crate::{atomic_file::write_atomic, history::normalize_reading};

pub(crate) const USER_ENTRY_COST: i16 = -4000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserDictEntry {
    pub reading: String,
    pub surface: String,
    #[serde(default = "noun")]
    pub pos: String,
    #[serde(default)]
    pub comment: String,
}

fn noun() -> String {
    "名詞".to_owned()
}

#[derive(Debug, thiserror::Error)]
pub enum UserDictError {
    #[error("user dictionary I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid user dictionary JSON: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Default)]
pub struct UserDict {
    path: Option<PathBuf>,
    entries: Vec<UserDictEntry>,
    mtime: Option<SystemTime>,
}

impl UserDict {
    /// Opens a JSON dictionary or creates an empty in-memory dictionary for a missing file.
    pub fn load(path: &Path) -> Result<Self, UserDictError> {
        let mut dict = Self {
            path: Some(path.to_path_buf()),
            ..Self::default()
        };
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(dict),
            Err(error) => return Err(error.into()),
        };
        dict.mtime = file.metadata()?.modified().ok();
        dict.entries = serde_json::from_reader(io::BufReader::new(file))?;
        Ok(dict)
    }

    /// Atomically saves the dictionary. A default dictionary is memory-only.
    pub fn save(&self) -> Result<(), UserDictError> {
        if let Some(path) = &self.path {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                fs::create_dir_all(parent)?;
            }
            write_atomic(path, &serde_json::to_vec_pretty(&self.entries)?)?;
        }
        Ok(())
    }

    /// Reloads after an external change. A malformed replacement leaves the last good copy in use.
    pub fn reload_if_changed(&mut self) -> bool {
        let Some(path) = &self.path else {
            return false;
        };
        let mtime = match fs::metadata(path) {
            Ok(metadata) => metadata.modified().ok(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(_) => return false,
        };
        if mtime == self.mtime {
            return false;
        }
        match Self::load(path) {
            Ok(reloaded) => {
                *self = reloaded;
                true
            }
            Err(_) => false,
        }
    }

    pub fn entries(&self) -> &[UserDictEntry] {
        &self.entries
    }

    /// Inserts or replaces a normalized (reading, surface) pair. Returns false for empty entries.
    pub fn add_or_update(&mut self, mut entry: UserDictEntry) -> bool {
        entry.reading = entry.reading.trim().to_owned();
        entry.surface = entry.surface.trim().to_owned();
        if entry.reading.is_empty() || entry.surface.is_empty() {
            return false;
        }
        if entry.pos.trim().is_empty() {
            entry.pos = noun();
        }
        let normalized = normalize_reading(&entry.reading);
        if let Some(existing) = self.entries.iter_mut().find(|existing| {
            existing.surface == entry.surface && normalize_reading(&existing.reading) == normalized
        }) {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
        true
    }

    pub fn remove(&mut self, reading: &str, surface: &str) -> bool {
        let reading = normalize_reading(reading);
        let surface = surface.trim();
        let len = self.entries.len();
        self.entries.retain(|entry| {
            entry.surface != surface || normalize_reading(&entry.reading) != reading
        });
        self.entries.len() != len
    }

    pub fn search(&self, query: &str) -> Vec<&UserDictEntry> {
        let query = query.trim().to_lowercase();
        let reading_query = normalize_reading(&query);
        self.entries
            .iter()
            .filter(|entry| {
                normalize_reading(&entry.reading.to_lowercase()).contains(&reading_query)
                    || entry.surface.to_lowercase().contains(&query)
                    || entry.pos.contains(&query)
                    || entry.comment.to_lowercase().contains(&query)
            })
            .collect()
    }

    /// Imports valid three- and four-column entries and returns the number of rows applied.
    pub fn import_mozc_tsv(&mut self, tsv: &str) -> usize {
        let mut imported = 0;
        for line in tsv.trim_start_matches('\u{feff}').lines() {
            if line.trim_start().starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut fields = line.split('\t');
            let (Some(reading), Some(surface), Some(pos)) =
                (fields.next(), fields.next(), fields.next())
            else {
                continue;
            };
            let comment = fields.next().unwrap_or_default();
            if fields.next().is_none()
                && self.add_or_update(UserDictEntry {
                    reading: reading.to_owned(),
                    surface: surface.to_owned(),
                    pos: pos.trim().to_owned(),
                    comment: comment.to_owned(),
                })
            {
                imported += 1;
            }
        }
        imported
    }

    pub fn export_mozc_tsv(&self) -> String {
        let mut tsv = String::new();
        for entry in &self.entries {
            let fields = [&entry.reading, &entry.surface, &entry.pos, &entry.comment];
            tsv.push_str(
                &fields
                    .map(|field| field.replace(['\t', '\r', '\n'], " "))
                    .join("\t"),
            );
            tsv.push('\n');
        }
        tsv
    }

    pub fn dynamic_entries(&self) -> Vec<DynamicEntry> {
        self.dynamic_entries_matching(None)
    }

    pub(crate) fn dynamic_entries_for(&self, reading: &str) -> Vec<DynamicEntry> {
        self.dynamic_entries_matching(Some(&normalize_reading(reading)))
    }

    fn dynamic_entries_matching(&self, target: Option<&str>) -> Vec<DynamicEntry> {
        self.entries
            .iter()
            .filter_map(|entry| {
                let reading = normalize_reading(&entry.reading);
                if reading.is_empty()
                    || entry.surface.trim().is_empty()
                    || target.is_some_and(|target| !target.contains(&reading))
                {
                    return None;
                }
                Some(DynamicEntry {
                    reading,
                    surface: entry.surface.clone(),
                    lid: 0,
                    rid: 0,
                    cost: USER_ENTRY_COST,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchanges_mozc_rows_and_defaults_missing_pos() {
        let mut dict = UserDict::default();
        assert_eq!(
            dict.import_mozc_tsv(
                "\u{feff}# Mozc\r\n\nかなで\t奏\t人名\r\nカナデ\t奏\t\t名前\n無効\t列不足\n"
            ),
            2
        );
        assert_eq!(dict.entries().len(), 1);
        assert_eq!(dict.search("カナ")[0].pos, "名詞");
        assert_eq!(dict.search("名前")[0].surface, "奏");
        assert_eq!(dict.export_mozc_tsv(), "カナデ\t奏\t名詞\t名前\n");
        assert_eq!(dict.dynamic_entries()[0].reading, "かなで");
        assert_eq!(dict.dynamic_entries()[0].cost, -4000);
        assert!(dict.remove("かなで", "奏"));
        let entry: UserDictEntry =
            serde_json::from_str(r#"{"reading":"みず","surface":"水"}"#).unwrap();
        assert_eq!(entry.pos, "名詞");
    }

    #[test]
    fn roundtrips_and_reloads_preserving_last_good_data() {
        let path =
            std::env::temp_dir().join(format!("kotoha-user-dict-{}.json", std::process::id()));
        let mut writer = UserDict::load(&path).unwrap();
        let mut reader = UserDict::load(&path).unwrap();
        assert!(reader.entries().is_empty());
        assert_eq!(writer.import_mozc_tsv("いのり\t祈り\t名詞"), 1);
        writer.save().unwrap();
        assert!(reader.reload_if_changed());
        assert_eq!(reader.entries(), writer.entries());
        fs::write(&path, "[broken").unwrap();
        assert!(!reader.reload_if_changed());
        assert_eq!(reader.entries(), writer.entries());
        fs::remove_file(&path).unwrap();
        assert!(reader.reload_if_changed());
        assert!(reader.entries().is_empty());
    }
}
