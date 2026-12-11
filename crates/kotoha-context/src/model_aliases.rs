//! Offline model names with a periodically refreshed public OpenRouter catalog.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kotoha_core::DynamicEntry;
use serde::{Deserialize, Serialize};

use crate::{atomic_file::write_atomic, history::normalize_reading};

const CATALOG_URL: &str = "https://openrouter.ai/api/v1/models";
const CACHE_TTL: u64 = 24 * 60 * 60;
const RETRY_DELAY: Duration = Duration::from_secs(5 * 60);
const CHECK_INTERVAL: Duration = Duration::from_secs(1);

struct Family {
    aliases: &'static [&'static str],
    defaults: &'static [&'static str],
}

const FAMILIES: &[Family] = &[
    Family {
        aliases: &["sol", "そる"],
        defaults: &["ChatGPT 6.2 Sol", "GPT-6.2 Sol"],
    },
    Family {
        aliases: &["astra", "あすとら"],
        defaults: &["GPT-6.2 Astra", "ChatGPT 6.2 Astra"],
    },
    Family {
        aliases: &["terra", "てら"],
        defaults: &["GPT-6.1 Terra"],
    },
    Family {
        aliases: &["luna", "るな"],
        defaults: &["GPT-6.1 Luna"],
    },
    Family {
        aliases: &["gpt", "chatgpt", "じーぴーてぃー", "ちゃっとじーぴーてぃー"],
        defaults: &["ChatGPT 6.2 Sol", "GPT-6.2 Sol"],
    },
    Family {
        aliases: &["opus", "おぱす"],
        defaults: &["Claude Opus 5.5"],
    },
    Family {
        aliases: &["sonnet", "そねっと"],
        defaults: &["Claude Sonnet 5.5"],
    },
    Family {
        aliases: &["haiku", "はいく"],
        defaults: &["Claude Haiku 5.5"],
    },
    Family {
        aliases: &["fable", "ふぇいぶる"],
        defaults: &["Claude Fable 5.2"],
    },
    Family {
        aliases: &["claude", "くろーど"],
        defaults: &["Claude Opus 5.5", "Claude Sonnet 5.5"],
    },
    Family {
        aliases: &["hydrogen", "はいどろじぇん"],
        defaults: &["Gemini 4 Hydrogen"],
    },
    Family {
        aliases: &["neon", "ねおん"],
        defaults: &["Gemini 4 Neon"],
    },
    Family {
        aliases: &["carbon", "かーぼん"],
        defaults: &["Gemini 4 Carbon"],
    },
    Family {
        aliases: &["gemini", "じぇみに"],
        defaults: &["Gemini 4 Hydrogen", "Gemini 4 Neon"],
    },
    Family {
        aliases: &["glm", "じーえるえむ"],
        defaults: &["GLM-5.3", "GLM-5.3 Flash"],
    },
    Family {
        aliases: &["deepseek", "でぃーぷしーく"],
        defaults: &["DeepSeek-V4.1"],
    },
    Family {
        aliases: &["grok", "ぐろっく"],
        defaults: &["Grok 4", "Grok Build"],
    },
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelAliasSnapshot {
    pub fetched_at_unix: u64,
    /// Conversion candidates organized by the first ASCII alias of each family.
    pub entries: BTreeMap<String, Vec<String>>,
}

impl Default for ModelAliasSnapshot {
    fn default() -> Self {
        Self {
            fetched_at_unix: 0,
            entries: FAMILIES
                .iter()
                .map(|family| {
                    (
                        family.aliases[0].to_owned(),
                        family
                            .defaults
                            .iter()
                            .map(|name| (*name).to_owned())
                            .collect(),
                    )
                })
                .collect(),
        }
    }
}

#[derive(Debug, Default)]
pub struct ModelAliasRegistry {
    snapshot: ModelAliasSnapshot,
    cache: Option<Cache>,
}

#[derive(Debug)]
struct Cache {
    path: PathBuf,
    mtime: Option<SystemTime>,
    auto_refresh: bool,
    last_check: Instant,
}

impl ModelAliasRegistry {
    /// Loads cached names when available and uses the built-in catalog immediately otherwise.
    pub fn load(cache_path: &Path) -> Self {
        Self::with_cache(cache_path.to_path_buf(), false)
    }

    /// Loads cached names and optionally refreshes stale data in the background.
    pub fn with_cache(path: PathBuf, auto_refresh: bool) -> Self {
        let mtime = modified(&path);
        let snapshot = read_snapshot(&path).unwrap_or_default();
        if auto_refresh && !is_fresh(&snapshot, epoch_seconds()) {
            spawn_background_refresh_if_stale(path.clone());
        }
        Self {
            snapshot,
            cache: Some(Cache {
                path,
                mtime,
                auto_refresh,
                last_check: Instant::now(),
            }),
        }
    }

    /// Picks up cache changes and, when enabled, schedules a refresh if the TTL has elapsed.
    pub fn reload_if_changed(&mut self) -> bool {
        let Some(cache) = &mut self.cache else {
            return false;
        };
        if cache.last_check.elapsed() < CHECK_INTERVAL {
            return false;
        }
        cache.last_check = Instant::now();
        let mtime = modified(&cache.path);
        let mut changed = false;
        if mtime != cache.mtime
            && let Ok(snapshot) = read_snapshot(&cache.path)
        {
            changed = snapshot != self.snapshot;
            self.snapshot = snapshot;
            cache.mtime = mtime;
        }
        if cache.auto_refresh && !is_fresh(&self.snapshot, epoch_seconds()) {
            spawn_background_refresh_if_stale(cache.path.clone());
        }
        changed
    }

    pub fn lookup_candidates(&self, reading: &str) -> Vec<DynamicEntry> {
        let normalized = normalize_reading(reading).to_ascii_lowercase();
        let Some(family) = FAMILIES
            .iter()
            .find(|family| family.aliases.contains(&normalized.as_str()))
        else {
            return Vec::new();
        };
        self.snapshot
            .entries
            .get(family.aliases[0])
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(index, surface)| DynamicEntry {
                reading: reading.to_owned(),
                surface: surface.clone(),
                lid: 0,
                rid: 0,
                cost: 2100 + index as i16 * 200,
            })
            .collect()
    }
}

#[derive(Deserialize)]
struct CatalogResponse {
    data: Vec<RemoteModel>,
}

#[derive(Deserialize)]
struct RemoteModel {
    id: String,
    name: String,
}

/// Fetches the public model list without credentials, then atomically installs a merged snapshot.
pub fn refresh_from_openrouter(cache_path: &Path) -> Result<ModelAliasSnapshot, String> {
    let output = Command::new("curl")
        .args([
            "--disable",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--connect-timeout",
            "3",
            "--max-time",
            "6",
            "--max-filesize",
            "8388608",
            CATALOG_URL,
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("could not run curl: {error}"))?;
    if !output.status.success() {
        return Err(format!("OpenRouter request failed ({})", output.status));
    }
    write_catalog(cache_path, &output.stdout, epoch_seconds())
}

fn write_catalog(cache_path: &Path, data: &[u8], now: u64) -> Result<ModelAliasSnapshot, String> {
    let response: CatalogResponse =
        serde_json::from_slice(data).map_err(|error| error.to_string())?;
    if response.data.is_empty() {
        return Err("OpenRouter returned an empty catalog".to_owned());
    }
    let snapshot = merge_catalog(response, now);
    let json = serde_json::to_vec_pretty(&snapshot).map_err(|error| error.to_string())?;
    write_atomic(cache_path, &json).map_err(|error| error.to_string())?;
    Ok(snapshot)
}

/// Starts at most one automatic attempt per cache path in a five-minute interval.
pub fn spawn_background_refresh_if_stale(cache_path: PathBuf) {
    static ATTEMPTS: OnceLock<Mutex<HashMap<PathBuf, Instant>>> = OnceLock::new();
    let attempts = ATTEMPTS.get_or_init(Mutex::default);
    let Ok(mut recent) = attempts.lock() else {
        return;
    };
    recent.retain(|_, attempted| attempted.elapsed() < RETRY_DELAY);
    if recent.contains_key(&cache_path) {
        return;
    }
    recent.insert(cache_path.clone(), Instant::now());
    let worker_path = cache_path.clone();
    let worker = std::thread::Builder::new()
        .name("kotoha-model-catalog".to_owned())
        .spawn(move || {
            let fresh = read_snapshot(&worker_path)
                .is_ok_and(|snapshot| is_fresh(&snapshot, epoch_seconds()));
            if !fresh {
                let _ = refresh_from_openrouter(&worker_path);
            }
        });
    if worker.is_err() {
        recent.remove(&cache_path);
    }
}

fn epoch_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn is_fresh(snapshot: &ModelAliasSnapshot, now: u64) -> bool {
    now.checked_sub(snapshot.fetched_at_unix)
        .is_some_and(|age| age < CACHE_TTL)
        && snapshot.fetched_at_unix != 0
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

fn read_snapshot(path: &Path) -> Result<ModelAliasSnapshot, String> {
    let bytes = fs::read(path).map_err(|error| error.to_string())?;
    let saved: ModelAliasSnapshot =
        serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let mut snapshot = ModelAliasSnapshot {
        fetched_at_unix: saved.fetched_at_unix,
        ..ModelAliasSnapshot::default()
    };

    for family in FAMILIES {
        let key = family.aliases[0];
        if key == "claude" {
            continue;
        }
        let Some(cached) = saved.entries.get(key) else {
            continue;
        };
        let minimum = model_version(family.defaults[0]).unwrap_or_default();
        let mut newer: Vec<_> = cached
            .iter()
            .filter(|name| {
                valid_name(name) && model_version(name).is_some_and(|value| value > minimum)
            })
            .take(2)
            .cloned()
            .collect();
        let defaults = snapshot.entries.get_mut(key).expect("built-in family");
        for name in defaults.drain(..) {
            if !newer.contains(&name) {
                newer.push(name);
            }
        }
        *defaults = newer;
    }
    merge_claude_alias(&mut snapshot);
    Ok(snapshot)
}

type Version = [u16; 3];

fn model_version(name: &str) -> Option<Version> {
    let mut parts = name
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty());
    let major = parts.find_map(|part| version_component(part.trim_start_matches(['v', 'V'])))?;
    let minor = parts.next().and_then(version_component).unwrap_or(0);
    let patch = parts.next().and_then(version_component).unwrap_or(0);
    Some([major, minor, patch])
}

fn version_component(part: &str) -> Option<u16> {
    part.parse::<u16>().ok().filter(|value| *value <= 99)
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && !name.chars().any(char::is_control)
}

fn merge_catalog(response: CatalogResponse, now: u64) -> ModelAliasSnapshot {
    let mut winners = BTreeMap::new();
    for model in &response.data {
        let Some((provider, slug)) = model.id.split_once('/') else {
            continue;
        };
        let Some(version) = model_version(slug) else {
            continue;
        };
        let slug_family = slug.split(':').next().unwrap_or(slug);
        let tags: Vec<_> = slug_family
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .collect();
        let variant = tags.iter().any(|tag| {
            matches!(
                *tag,
                "preview" | "experimental" | "exp" | "mini" | "nano" | "flash" | "lite"
            )
        }) || slug.contains(':');
        let name = model
            .name
            .split_once(": ")
            .map_or(model.name.as_str(), |(_, name)| name)
            .trim();
        if !valid_name(name)
            || model_version(name) != Some(version)
            || tags.iter().any(|tag| {
                matches!(
                    *tag,
                    "image" | "audio" | "embedding" | "moderation" | "tts" | "codex"
                )
            })
        {
            continue;
        }
        let rank = (version, !variant);
        for &key in matching_families(provider, slug_family, &tags)
            .iter()
            .flatten()
        {
            match winners.entry(key) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert((rank, name));
                }
                std::collections::btree_map::Entry::Occupied(mut entry)
                    if rank > entry.get().0 || (rank == entry.get().0 && name < entry.get().1) =>
                {
                    entry.insert((rank, name));
                }
                _ => {}
            }
        }
    }

    let mut snapshot = ModelAliasSnapshot {
        fetched_at_unix: now,
        ..ModelAliasSnapshot::default()
    };
    for (key, ((version, _), name)) in winners {
        let candidates = snapshot.entries.get_mut(key).expect("built-in family");
        if model_version(&candidates[0]).is_none_or(|builtin| version > builtin) {
            candidates.insert(0, name.to_owned());
        }
    }
    merge_claude_alias(&mut snapshot);
    snapshot
}

fn merge_claude_alias(snapshot: &mut ModelAliasSnapshot) {
    let claude: Vec<_> = ["opus", "sonnet"]
        .into_iter()
        .map(|key| snapshot.entries[key][0].clone())
        .chain(snapshot.entries["claude"].iter().cloned())
        .fold(Vec::new(), |mut candidates, name| {
            if !candidates.contains(&name) {
                candidates.push(name);
            }
            candidates
        });
    snapshot.entries.insert("claude".to_owned(), claude);
}

fn matching_families(provider: &str, slug: &str, tags: &[&str]) -> [Option<&'static str>; 2] {
    let tier = |names: &[&'static str]| names.iter().copied().find(|name| tags.contains(name));
    match provider {
        "openai" if slug.starts_with("gpt-") || slug.starts_with("chatgpt-") => {
            [Some("gpt"), tier(&["sol", "astra", "terra", "luna"])]
        }
        "anthropic" if slug.starts_with("claude-") => {
            [tier(&["opus", "sonnet", "haiku", "fable"]), None]
        }
        "google" if slug.starts_with("gemini-") => {
            [Some("gemini"), tier(&["hydrogen", "neon", "carbon"])]
        }
        "deepseek" if slug.starts_with("deepseek-") => [Some("deepseek"), None],
        "z-ai" if slug.starts_with("glm-") => [Some("glm"), None],
        "x-ai" if slug.starts_with("grok-") => [Some("grok"), None],
        _ => [None, None],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_catalog_accepts_kana_and_ascii_case() {
        let registry = ModelAliasRegistry::default();
        assert_eq!(
            registry.lookup_candidates("SOL")[0].surface,
            "ChatGPT 6.2 Sol"
        );
        assert_eq!(
            registry.lookup_candidates("ジェミニ")[0].surface,
            "Gemini 4 Hydrogen"
        );
        assert_eq!(
            registry.lookup_candidates("はいく")[0].surface,
            "Claude Haiku 5.5"
        );
        assert!(registry.lookup_candidates("unknown").is_empty());
    }

    #[test]
    fn catalog_uses_numeric_versions_and_preserves_newer_builtins() {
        let path =
            std::env::temp_dir().join(format!("kotoha-model-aliases-{}.json", std::process::id()));
        let data = br#"{"data":[
            {"id":"anthropic/claude-opus-5.4","name":"Anthropic: Claude Opus 5.4"},
            {"id":"anthropic/claude-sonnet-5.9","name":"Anthropic: Claude Sonnet 5.9"},
            {"id":"anthropic/claude-sonnet-5.10","name":"Anthropic: Claude Sonnet 5.10"},
            {"id":"openai/gpt-7-sol","name":"OpenAI: GPT-7 Sol"},
            {"id":"google/gemini-3.1-pro","name":"Google: Gemini 3.1 Pro"},
            {"id":"google/gemini-4.5-neon","name":"Google: Gemini 4.5 Neon"},
            {"id":"openai/gpt-9-image","name":"OpenAI: GPT-9 Image"},
            {"id":"other/claude-opus-99","name":"Claude Opus 99"}
        ]}"#;
        let snapshot = write_catalog(&path, data, CACHE_TTL).unwrap();
        assert!(is_fresh(&snapshot, 2 * CACHE_TTL - 1));
        assert!(!is_fresh(&snapshot, 2 * CACHE_TTL));
        let registry = ModelAliasRegistry::load(&path);
        assert_eq!(
            registry.lookup_candidates("opus")[0].surface,
            "Claude Opus 5.5"
        );
        assert_eq!(
            registry.lookup_candidates("sonnet")[0].surface,
            "Claude Sonnet 5.10"
        );
        assert_eq!(
            registry.lookup_candidates("claude")[1].surface,
            "Claude Sonnet 5.10"
        );
        assert_eq!(registry.lookup_candidates("ソル")[0].surface, "GPT-7 Sol");
        assert_eq!(registry.lookup_candidates("gpt")[0].surface, "GPT-7 Sol");
        assert_eq!(
            registry.lookup_candidates("neon")[0].surface,
            "Gemini 4.5 Neon"
        );
        assert_eq!(
            registry.lookup_candidates("gemini")[0].surface,
            "Gemini 4.5 Neon"
        );
        assert!(write_catalog(&path, b"broken", 0).is_err());
        assert_eq!(registry.snapshot, read_snapshot(&path).unwrap());
        fs::remove_file(path).unwrap();
    }
}
