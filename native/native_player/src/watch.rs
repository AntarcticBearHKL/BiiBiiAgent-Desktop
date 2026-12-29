//! Per-video watch progress, keyed by `bvid:cid`.
//!
//! Bilibili resumes a video on the last watched position, but the official
//! history endpoint only returns the most recent rows and is a network round
//! trip. The player therefore keeps its own progress file beside
//! `player_state.json` and updates it while a video plays; the history
//! endpoint stays as the fallback for videos this install has never opened.
//!
//! Both paths share the same rule: a position under three seconds is just the
//! opening credits, and a position within five seconds of the end means the
//! video was finished, so the next start is from zero (watching it again).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// File name inside `biibiagent::paths::root()`.
pub const FILE_NAME: &str = "watch_progress.json";

/// Do not resume below this position: the video barely started.
pub const MIN_RESUME_MS: u64 = 3_000;

/// Do not resume when this close to the end: the video was finished.
pub const END_GUARD_MS: u64 = 5_000;

/// Bound the file so years of viewing cannot grow it without limit. Oldest
/// entries are dropped first when the cap is exceeded.
const MAX_ENTRIES: usize = 500;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WatchEntry {
    pub position_ms: u64,
    pub duration_ms: u64,
    /// Unix seconds of the last update.
    pub updated_at: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct WatchFile {
    entries: BTreeMap<String, WatchEntry>,
}

impl WatchFile {
    fn load(path: &Path) -> Self {
        let Ok(data) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str(&data).unwrap_or_default()
    }

    fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let data = serde_json::to_string_pretty(self)?;
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, data)?;
        std::fs::rename(&temporary, path)
    }
}

fn key(bvid: &str, cid: u64) -> String {
    format!("{bvid}:{cid}")
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// True when a stored position is close enough to the end to count as
/// finished. Both the resume rule and the 选集 progress bars use this so a row
/// never says "已看完" while the player would still resume it.
pub fn finished(position_ms: u64, duration_ms: u64) -> bool {
    duration_ms > 0 && position_ms.saturating_add(END_GUARD_MS) >= duration_ms
}

/// True when a stored position is worth resuming from.
pub fn usable_resume(position_ms: u64, duration_ms: u64) -> Option<u64> {
    if position_ms < MIN_RESUME_MS {
        return None;
    }
    if finished(position_ms, duration_ms) {
        return None;
    }
    Some(position_ms)
}

/// Path of the progress file beside `player_state.json`.
pub fn progress_path() -> PathBuf {
    biibiagent::paths::root().join(FILE_NAME)
}

/// Every bvid in the ledger, including finished videos. The home feed's
/// 过滤看过 switch uses this as its watched set; a video with any recorded
/// position counts, exactly like the mobile `WatchProgressStore.hasWatched`.
pub fn watched_bvids() -> Vec<String> {
    let file = WatchFile::load(&progress_path());
    let mut bvids = BTreeSet::new();
    for key in file.entries.keys() {
        if let Some(bvid) = key.split(':').next() {
            let bvid = bvid.trim();
            if !bvid.is_empty() {
                bvids.insert(bvid.to_string());
            }
        }
    }
    bvids.into_iter().collect()
}

/// Last stored position for one part, already filtered by the resume rules.
pub fn lookup(bvid: &str, cid: u64, duration_ms: u64) -> Option<u64> {
    let path = progress_path();
    let _guard = LOCK.lock().ok()?;
    lookup_from(&path, bvid, cid, duration_ms)
}

fn lookup_from(path: &Path, bvid: &str, cid: u64, duration_ms: u64) -> Option<u64> {
    if bvid.trim().is_empty() || cid == 0 {
        return None;
    }
    let file = WatchFile::load(path);
    let entry = file.entries.get(&key(bvid, cid))?;
    let duration = if duration_ms > 0 {
        duration_ms
    } else {
        entry.duration_ms
    };
    usable_resume(entry.position_ms, duration)
}

/// Every stored part of one video, keyed by cid. The player's 选集 list uses
/// this snapshot to paint one progress bar per row without reopening the file
/// for each page.
pub fn parts(bvid: &str) -> BTreeMap<u64, WatchEntry> {
    if bvid.trim().is_empty() {
        return BTreeMap::new();
    }
    let path = progress_path();
    let Ok(_guard) = LOCK.lock() else {
        return BTreeMap::new();
    };
    parts_from(&path, bvid)
}

fn parts_from(path: &Path, bvid: &str) -> BTreeMap<u64, WatchEntry> {
    let file = WatchFile::load(path);
    file.entries
        .iter()
        .filter_map(|(key, entry)| {
            let (stored_bvid, stored_cid) = key.split_once(':')?;
            if stored_bvid != bvid {
                return None;
            }
            Some((stored_cid.parse().ok()?, entry.clone()))
        })
        .collect()
}

/// Store the current playback position for one part.
pub fn record(bvid: &str, cid: u64, position_ms: u64, duration_ms: u64) {
    let path = progress_path();
    let Ok(_guard) = LOCK.lock() else {
        return;
    };
    if let Err(error) = record_into(&path, bvid, cid, position_ms, duration_ms) {
        crate::log::line(&format!(
            "watch progress save failed bvid={bvid} cid={cid} err={error:#}"
        ));
    }
}

fn record_into(
    path: &Path,
    bvid: &str,
    cid: u64,
    position_ms: u64,
    duration_ms: u64,
) -> anyhow::Result<()> {
    if bvid.trim().is_empty() || cid == 0 || position_ms == 0 {
        return Ok(());
    }
    let position_ms = if duration_ms > 0 {
        position_ms.min(duration_ms)
    } else {
        position_ms
    };
    let mut file = WatchFile::load(path);
    file.entries.insert(
        key(bvid, cid),
        WatchEntry {
            position_ms,
            duration_ms,
            updated_at: now_secs(),
        },
    );
    if file.entries.len() > MAX_ENTRIES {
        let mut order: Vec<(u64, String)> = file
            .entries
            .iter()
            .map(|(key, entry)| (entry.updated_at, key.clone()))
            .collect();
        order.sort_unstable();
        let drop_count = file.entries.len() - MAX_ENTRIES;
        for (_, key) in order.into_iter().take(drop_count) {
            file.entries.remove(&key);
        }
    }
    file.save(path)?;
    Ok(())
}

static LOCK: Mutex<()> = Mutex::new(());


