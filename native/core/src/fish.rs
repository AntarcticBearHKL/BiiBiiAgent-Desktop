//! 养鱼：一条住在鱼缸里的鲸鱼（DeepSeek）替鱼主人先看视频。
//!
//! The engine walks the home feed and runs an auditable **watch plan** per
//! video (see `fishwatch`): metadata, official subtitle/outline, top comments
//! and danmaku peaks, optional sampled frames observed by DeepSeek vision. It
//! then asks DeepSeek for a verdict and
//! stores both the verdict and its evidence in an embedded SQLite database
//! (`fish.db`, next to `settings.json`).
//!
//! Design rules that the rest of this module relies on:
//!
//! * **Every channel is a step.** A step that cannot run is recorded as
//!   `skipped(reason)` and the evidence line says so; it never silently
//!   disappears. Tiers (T0–T4) are presets of steps; the owner may edit each
//!   switch, which becomes 自定义.
//! * **Never invent numbers.** Token counts come from DeepSeek's `usage`
//!   block (vision batches included); coverage is *timed seconds covered*, not
//!   characters.
//! * **One worker thread, one video at a time.** The worker `block_on`s the
//!   process-wide Tokio runtime; `conclusion/get` is spaced by
//!   [`crate::fishwatch::transcript::ConclusionGate`].
//!
//! The UI layer consumes [`FishEngine::snapshot`], [`FishEngine::stats`] and
//! [`FishEngine::verdicts`]; it never touches SQLite itself. Live progress is
//! pushed through [`FishEngine::set_step_hook`] and also mirrored in
//! `FishSnapshot::progress`, so a polling page sees the same step checklist.
//!
//! Lifecycle is generation-safe: [`FishEngine::start`] bumps a worker
//! generation, [`FishEngine::pause`] finishes the current video,
//! [`FishEngine::pause_now`] cancels it and returns the queue row, and
//! [`FishEngine::stop`] / [`FishEngine::shutdown`] invalidate the generation
//! and end the worker. The native page calls `shutdown` from `Drop`; a
//! navigation hook in `app.rs` is still needed to call it when leaving the page
//! before app exit.

// The engine's surface is consumed by the UI layer, which is wired in a later
// pass (`main.rs` and `ui/app.slint` belong to another change). Until then the
// whole module would be one long dead-code warning; remove this once
// `snapshot`/`stats`/`verdicts` are called from the app.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use md5::{Digest, Md5};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bilibili::{FavFolderState, Session};
use crate::fishwatch::agent::{AgentImageView, AgentReplyView, AgentStepView, AgentView};
use crate::fishwatch::agent_tools::{self, Candidate, OpenedVideo};
use crate::fishwatch::evidence::{Evidence, StepRecord};
use crate::fishwatch::frames::lab::{self, MovieSource};
use crate::fishwatch::montage;
use crate::fishwatch::poster;
use crate::fishwatch::steps::StepId;
use crate::fishwatch::transcript::ConclusionGate;
use crate::fishwatch::{
    DeepseekOptions, Gathered, Meta, ProgressHook, StepProgress, StepSelection, VisionOptions,
    WatchConfig, WatchCtx, WatchRun,
};
use crate::settings::{self, Settings};

/// One feed card, as handed over by `bilibili::homepage_feed_from`.
pub type FeedItem = crate::bilibili::FeedVideo;

/// `fish.db` lives beside `settings.json`, i.e. in the project root.
const DB_FILE: &str = "fish.db";

// ---------------------------------------------------------------------------
// 食谱 (prompt presets)
// ---------------------------------------------------------------------------

/// One selectable "recipe": the instruction the owner can swap in one click
/// instead of writing a prompt from scratch.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct FishPreset {
    /// Stable id, so the picker can mark the active card after a restart.
    pub id: &'static str,
    /// Card title (2–4 characters read best).
    pub name: &'static str,
    /// One line under the title, explaining the taste.
    pub tagline: &'static str,
    /// What is written into `settings.fish_instruction`.
    pub body: &'static str,
}

/// The built-in recipes, in the order the picker shows them. The first one is
/// the default the app ships with.
pub const PRESETS: &[FishPreset] = &[
    FishPreset {
        id: "strict",
        name: "严格影评人",
        tagline: "默认。注水、复述、广告直接扣分",
        body: "按影评人的标准判断：值不值得花时间。注水、复述剧情、广告直接指出并扣分。",
    },
    FishPreset {
        id: "bait",
        name: "标题党克星",
        tagline: "标题与内容不符就吐刺",
        body: "只判断标题与内容是否一致。不一致就判不看，并引用最能证明不一致的那句话。",
    },
    FishPreset {
        id: "digest",
        name: "干货提取器",
        tagline: "只留可执行的步骤和参数",
        body: "只找可执行的东西：步骤、参数、结论、链接。找不到就判不看。",
    },
    FishPreset {
        id: "learner",
        name: "学习向导",
        tagline: "适不适合入门、缺什么前置",
        body: "判断适不适合入门：需要什么前置知识、能学到什么、哪一段讲得不清楚。",
    },
    FishPreset {
        id: "timebox",
        name: "时间管家",
        tagline: "给时间戳，只建议看哪几段",
        body: "估算最少需要看哪几段，给出时间戳；其余段落建议跳过。",
    },
    FishPreset {
        id: "debate",
        name: "争议雷达",
        tagline: "评论区在争什么，谁说得对",
        body: "评论区在争什么？两派各自最强的一句话是什么？视频有没有回避争议。",
    },
    FishPreset {
        id: "tech",
        name: "技术审稿",
        tagline: "数据自洽吗，结论站得住吗",
        body: "检查技术细节：数据是否自洽、结论是否被材料支持、有没有明显错误。",
    },
    FishPreset {
        id: "vibe",
        name: "下饭指数",
        tagline: "好不好看，适不适合下饭",
        body: "纯娱乐向：好不好看、笑点或爽点在哪、适不适合吃饭时看。",
    },
    FishPreset {
        id: "cold",
        name: "冷面吐槽",
        tagline: "毒舌模式，但句句有据",
        body: "毒舌一点，直接说难听的真话；但每一条都必须有材料里的依据。",
    },
];

/// Every built-in recipe.
pub fn presets() -> &'static [FishPreset] {
    PRESETS
}

/// The recipe whose body is exactly `instruction`, if any. The picker uses it
/// to mark the active card; an edited instruction simply highlights nothing.
pub fn active_preset(instruction: &str) -> Option<&'static FishPreset> {
    let wanted = instruction.trim();
    PRESETS.iter().find(|preset| preset.body == wanted)
}

/// OpenCode Go's OpenAI-compatible chat completions endpoint. Every request
/// carries an `x-opencode-session` header for gateway routing.
const OPENCODE_GO_URL: &str = "https://opencode.ai/zen/go/v1/chat/completions";

/// A per-conversation routing id for OpenCode Go. The gateway only requires a
/// non-empty value; keeping it stable lets related turns share a route.
fn opencode_session(prefix: &str) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!(
        "biibiagent-{prefix}-{stamp}-{}",
        SEQ.fetch_add(1, Ordering::Relaxed)
    )
}

/// DeepSeek V4.1 Flash's official peak window is Beijing time 09:00–12:00 and
/// 14:00–18:00 on weekdays. Holidays are not modelled; the UI labels the price
/// as an estimate.
fn deepseek_is_peak(at: SystemTime) -> bool {
    let secs = at
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let beijing = secs.saturating_add(8 * 3600);
    let days = beijing / 86_400;
    // 1970-01-01 was a Thursday; 0 = Sunday, 1 = Monday, ...
    let weekday = (days + 4) % 7;
    if weekday == 0 || weekday == 6 {
        return false;
    }
    let hour = (beijing % 86_400) / 3_600;
    (9..12).contains(&hour) || (14..18).contains(&hour)
}

/// Official DeepSeek V4.1 Flash CNY price for one request. Cache hit / miss
/// prices differ between peak and off-peak; output is priced separately.
fn deepseek_cost_cny(cached: u64, miss: u64, output: u64, peak: bool) -> f64 {
    let (hit_price, miss_price, out_price) = if peak {
        (0.04, 2.0, 8.0)
    } else {
        (0.02, 1.0, 4.0)
    };
    (cached as f64 * hit_price
        + miss as f64 * miss_price
        + output as f64 * out_price)
        / 1_000_000.0
}
/// Bump when [`SCHEMA`] changes; stored in `kv('schema_version')`.
const SCHEMA_VERSION: &str = "5";
/// Front of a transcript that is always kept, in characters.
const PROMPT_HEAD_CHARS: usize = 12_000;
/// Tail of a long transcript that is kept so the ending is never lost.
const PROMPT_TAIL_CHARS: usize = 800;
/// Description characters kept in the prompt (they arrive as one long line).
const PROMPT_DESC_CHARS: usize = 400;
/// One comment, after whitespace collapse, never exceeds this many characters.
const PROMPT_COMMENT_CHARS: usize = 240;
/// Total character budget for the comment section of the prompt.
const PROMPT_COMMENTS_BUDGET: usize = 2_000;
/// A video judged less than this long ago is not queued again.
const DEDUPE_WINDOW_S: i64 = 7 * 24 * 3600;
/// Busiest danmaku minutes kept in the fallback signal.
const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
    bvid       TEXT PRIMARY KEY,
    cid        INTEGER NOT NULL DEFAULT 0,
    title      TEXT NOT NULL DEFAULT '',
    up_mid     INTEGER NOT NULL DEFAULT 0,
    up_name    TEXT NOT NULL DEFAULT '',
    duration_s INTEGER NOT NULL DEFAULT 0,
    view_count INTEGER NOT NULL DEFAULT 0,
    pub_ts     INTEGER NOT NULL DEFAULT 0,
    cover      TEXT NOT NULL DEFAULT '',
    tname      TEXT NOT NULL DEFAULT '',
    first_seen INTEGER NOT NULL DEFAULT 0,
    last_seen  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS signals (
    bvid              TEXT PRIMARY KEY REFERENCES videos(bvid) ON DELETE CASCADE,
    summary           TEXT NOT NULL DEFAULT '',
    outline_json      TEXT NOT NULL DEFAULT '[]',
    transcript        TEXT NOT NULL DEFAULT '',
    transcript_source TEXT NOT NULL DEFAULT 'none',
    transcript_chars  INTEGER NOT NULL DEFAULT 0,
    comments_json     TEXT NOT NULL DEFAULT '[]',
    danmaku_json      TEXT NOT NULL DEFAULT '[]',
    conclusion_code   INTEGER NOT NULL DEFAULT 0,
    fetched_at        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS verdicts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    bvid         TEXT NOT NULL REFERENCES videos(bvid) ON DELETE CASCADE,
    at           INTEGER NOT NULL,
    model        TEXT NOT NULL DEFAULT '',
    prompt_hash  TEXT NOT NULL DEFAULT '',
    score        REAL NOT NULL DEFAULT 0,
    verdict      TEXT NOT NULL DEFAULT '也许',
    one_line     TEXT NOT NULL DEFAULT '',
    reasons_json TEXT NOT NULL DEFAULT '[]',
    tags_json    TEXT NOT NULL DEFAULT '[]',
    quote        TEXT NOT NULL DEFAULT '',
    tokens_in    INTEGER NOT NULL DEFAULT 0,
    tokens_out   INTEGER NOT NULL DEFAULT 0,
    elapsed_ms   INTEGER NOT NULL DEFAULT 0,
    error        TEXT,
    channels      TEXT NOT NULL DEFAULT '',
    coverage      REAL NOT NULL DEFAULT 0,
    coverage_note TEXT NOT NULL DEFAULT '',
    cost_ms       INTEGER NOT NULL DEFAULT 0,
    cost_bytes    INTEGER NOT NULL DEFAULT 0,
    cost_tokens   INTEGER NOT NULL DEFAULT 0,
    steps_json    TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS queue (
    bvid       TEXT PRIMARY KEY,
    state      TEXT NOT NULL DEFAULT 'pending',
    priority   INTEGER NOT NULL DEFAULT 0,
    attempts   INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS watched (
    bvid   TEXT PRIMARY KEY,
    at     INTEGER NOT NULL,
    source TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chats (
    id            TEXT PRIMARY KEY,
    title         TEXT NOT NULL DEFAULT '',
    created_at    INTEGER NOT NULL DEFAULT 0,
    updated_at    INTEGER NOT NULL DEFAULT 0,
    message_count INTEGER NOT NULL DEFAULT 0,
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    tokens_cached INTEGER NOT NULL DEFAULT 0,
    cost_cny      REAL NOT NULL DEFAULT 0,
    model_ms      INTEGER NOT NULL DEFAULT 0,
    data          TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS chat_messages (
    chat_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    ord     INTEGER NOT NULL DEFAULT 0,
    rev     INTEGER NOT NULL DEFAULT 0,
    payload TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (chat_id, step_id)
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_ord ON chat_messages(chat_id, ord);
CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_rev ON chat_messages(chat_id, rev);
CREATE TABLE IF NOT EXISTS chat_message_deletes (
    chat_id TEXT NOT NULL,
    step_id TEXT NOT NULL,
    rev     INTEGER NOT NULL,
    PRIMARY KEY (chat_id, step_id, rev)
);
CREATE TABLE IF NOT EXISTS chat_sync (
    chat_id    TEXT PRIMARY KEY,
    rev        INTEGER NOT NULL DEFAULT 0,
    meta       TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS active_findings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    bvid            TEXT NOT NULL,
    title           TEXT NOT NULL DEFAULT '',
    up_name         TEXT NOT NULL DEFAULT '',
    cover           TEXT NOT NULL DEFAULT '',
    score           REAL NOT NULL DEFAULT 0,
    verdict         TEXT NOT NULL DEFAULT '',
    one_line        TEXT NOT NULL DEFAULT '',
    why_you         TEXT NOT NULL DEFAULT '',
    highlights_json TEXT NOT NULL DEFAULT '[]',
    best_segment    TEXT NOT NULL DEFAULT '',
    time_cost_min   INTEGER NOT NULL DEFAULT 0,
    risks_json      TEXT NOT NULL DEFAULT '[]',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    confidence      REAL NOT NULL DEFAULT 0,
    created_at      INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'new'
);
CREATE TABLE IF NOT EXISTS active_seen (
    bvid TEXT PRIMARY KEY,
    at   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS active_runs (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    mode      TEXT NOT NULL DEFAULT 'fast',
    bvid      TEXT NOT NULL,
    title     TEXT NOT NULL DEFAULT '',
    up_name   TEXT NOT NULL DEFAULT '',
    cover     TEXT NOT NULL DEFAULT '',
    score     REAL NOT NULL DEFAULT 0,
    verdict   TEXT NOT NULL DEFAULT '',
    one_line  TEXT NOT NULL DEFAULT '',
    report    TEXT NOT NULL DEFAULT '',
    trace_json TEXT NOT NULL DEFAULT '{}',
    state     TEXT NOT NULL DEFAULT 'done',
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_cny  REAL NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS rec_groups (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL DEFAULT 0,
    source     TEXT NOT NULL DEFAULT '',
    label      TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS rec_items (
    group_id   INTEGER NOT NULL REFERENCES rec_groups(id) ON DELETE CASCADE,
    bvid       TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    up_name    TEXT NOT NULL DEFAULT '',
    cover      TEXT NOT NULL DEFAULT '',
    duration_s INTEGER NOT NULL DEFAULT 0,
    tags_json  TEXT NOT NULL DEFAULT '[]',
    rank       INTEGER NOT NULL DEFAULT 0,
    reason     TEXT NOT NULL DEFAULT '',
    opened_at  INTEGER,
    watched_ms INTEGER NOT NULL DEFAULT 0,
    progress   REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (group_id, bvid)
);
CREATE INDEX IF NOT EXISTS idx_verdicts_at ON verdicts(at DESC);
CREATE INDEX IF NOT EXISTS idx_queue_state ON queue(state, priority DESC);
CREATE INDEX IF NOT EXISTS idx_watched_at ON watched(at DESC);
CREATE INDEX IF NOT EXISTS idx_chats_updated ON chats(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_active_findings_at ON active_findings(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_active_runs_at ON active_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_rec_groups_at ON rec_groups(created_at DESC);
INSERT INTO kv (k, v) VALUES ('schema_version', '5') ON CONFLICT(k) DO UPDATE SET v = excluded.v;
"#;

/// 养鱼出巡的流水线。
const SYSTEM_PROMPT: &str = "你是一条住在鱼缸里的鲸鱼，替鱼主人先看视频。你的职责是替他做决定：\
这个视频到底要不要花时间看。只依据材料判断，不编造数字、不编造情节。\
默认必须给出“看”或“不看”；只有材料确实不足以判断时才用“也许”，并在 reasons 里写清楚缺什么。\
严格输出 JSON 对象，不要输出 JSON 以外的任何文字。";

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// What the engine is doing right now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum FishState {
    /// Nothing queued (or the last run finished its budget).
    Idle,
    /// `deepseek_key` is empty: no network at all until the user adds one.
    NeedsKey,
    Running,
    /// The queue is empty but auto-fill is on: the worker stays alive and
    /// waits for the page to feed it the next video.
    Waiting,
    Paused,
    /// The engine stopped on a fatal problem (e.g. `fish.db` became unwritable).
    Error(String),
}

impl Default for FishState {
    fn default() -> Self {
        FishState::Idle
    }
}

/// One poll of the engine: what the fish panel paints.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FishSnapshot {
    pub state: FishState,
    /// `pending` + `running` rows.
    pub queued: usize,
    /// Videos with a successful verdict (all time).
    pub done: u32,
    /// Queue rows currently in `error` state.
    pub errors: u32,
    /// `(bvid, title)` of the video being judged.
    pub current: Option<(String, String)>,
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// Live per-step channel for the current (or most recent) video. `None`
    /// before the first run and after a clear. Kept in the snapshot so a
    /// polling UI needs no second call; [`FishEngine::set_step_hook`] is the
    /// push-style equivalent.
    pub progress: Option<FishProgressView>,
    /// The same run as a chat transcript: prompt, tool rows, DeepSeek thinking
    /// and the reply card. Kept beside `progress` because the Agent panel uses
    /// the richer shape while older surfaces keep the checklist.
    pub agent: Option<AgentView>,
    /// True when the worker is in single-step mode.
    pub agent_debug: bool,
    /// True while the worker is stopped at a single-step approval gate.
    pub agent_waiting: bool,
    /// True while a conversational Agent turn is in flight.
    pub chat_busy: bool,
    /// True while a `fish-worker` thread exists.
    pub worker_alive: bool,
    /// The newest successful verdict.
    pub last: Option<VerdictView>,
    /// True while the active patrol loop is running.
    pub active_running: bool,
    /// What the patrol loop is doing now.
    pub active_note: String,
    /// `(bvid, title)` currently being examined by the patrol loop.
    pub active_current: Option<(String, String)>,
    /// `fast` | `agent` for the current or most recent active run.
    pub active_mode: String,
    /// Findings written by the current patrol run.
    pub active_found: u32,
    /// Candidates skipped by the current patrol run.
    pub active_skipped: u32,
    /// Chat-style trace of the current (or most recent) patrol video: system
    /// prompt, tool rows, model judgement and the finding reply.
    pub active_agent: Option<AgentView>,
    /// Cumulative model usage for the current patrol run.
    pub active_tokens_in: u64,
    pub active_tokens_out: u64,
    pub active_tokens_cached: u64,
    pub active_cost_cny: f64,
    /// Markdown report from the last one-shot 热门分析 run.
    pub active_report: Option<String>,
    /// 赛博湖泊 montage worker: progress and the last finished entry.
    pub montage: montage::MontageStatus,
    pub poster: poster::PosterStatus,
}

/// Model usage accumulated across every video the patrol has judged in this
/// run. The per-video trace keeps its own numbers; this is the run total the
/// header shows.
#[derive(Clone, Debug, Default)]
struct ActiveUsage {
    tokens_in: u64,
    tokens_out: u64,
    tokens_cached: u64,
    cost_cny: f64,
}

/// One finished video of a 热门分析 run, kept in rank order for the report.
struct RankingEntry {
    rank: usize,
    duration_s: u64,
    view: u64,
    finding: ActiveFinding,
}

/// The membership delta for one video. `added` / `removed` carry the folder
/// names so the tool result is readable without another lookup.
#[derive(Clone, Debug, Default)]
struct FavoriteChange {
    added: Vec<FavFolderState>,
    removed: Vec<FavFolderState>,
}

fn favorite_folders(session: &Session) -> Result<Vec<FavFolderState>> {
    runtime().block_on(session.fav_folders_all(0))
}

fn favorite_folder_json(folder: &FavFolderState) -> serde_json::Value {
    serde_json::json!({
        "folder_id": folder.id,
        "name": folder.name,
        "count": folder.count,
        "is_default": folder.is_default(),
    })
}

/// Resolve one folder selector: a numeric media_id, a numeric string, or the
/// exact (case-insensitive) folder name. Ambiguous names are rejected instead
/// of silently picking the first folder.
fn resolve_favorite_folder(
    folders: &[FavFolderState],
    selector: &serde_json::Value,
) -> Result<FavFolderState> {
    let text = selector
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let numeric = selector
        .as_i64()
        .or_else(|| text.and_then(|value| value.parse::<i64>().ok()))
        .filter(|id| *id > 0);
    if let Some(id) = numeric {
        if let Some(folder) = folders.iter().find(|folder| folder.id == id) {
            return Ok(folder.clone());
        }
    }
    let Some(name) = text else {
        bail!("收藏夹必须是 folder_id 或名称");
    };
    let matches: Vec<_> = folders
        .iter()
        .filter(|folder| folder.name.trim().eq_ignore_ascii_case(name))
        .cloned()
        .collect();
    match matches.len() {
        1 => Ok(matches[0].clone()),
        0 => {
            let available = folders
                .iter()
                .take(12)
                .map(|folder| format!("{}（{}）", folder.name, folder.id))
                .collect::<Vec<_>>()
                .join("、");
            bail!("找不到收藏夹「{name}」；现有：{available}")
        }
        _ => bail!("收藏夹名称「{name}」不唯一，请改用 folder_id"),
    }
}

/// Resolve an array of selectors (a single selector is accepted too) and
/// dedupe by media_id. Missing selectors use the default folder only when
/// `default_when_missing` is set.
fn favorite_targets(
    folders: &[FavFolderState],
    value: Option<&serde_json::Value>,
    default_when_missing: bool,
) -> Result<Vec<FavFolderState>> {
    let Some(value) = value else {
        if !default_when_missing {
            return Ok(Vec::new());
        }
        let fallback = folders
            .iter()
            .find(|folder| folder.is_default())
            .or_else(|| folders.first())
            .cloned()
            .ok_or_else(|| anyhow!("账号没有可用的收藏夹"))?;
        return Ok(vec![fallback]);
    };
    let mut selected = Vec::new();
    let mut seen = HashSet::new();
    let items: Vec<&serde_json::Value> = match value {
        serde_json::Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };
    for item in items {
        let folder = resolve_favorite_folder(folders, item)?;
        if seen.insert(folder.id) {
            selected.push(folder);
        }
    }
    Ok(selected)
}

fn favorite_aid(session: &Session, state: &AgentRunState, bvid: &str) -> Result<i64> {
    if let Some(opened) = state.opened.as_ref() {
        if opened.bvid == bvid {
            return Ok(opened.aid);
        }
    }
    Ok(runtime().block_on(session.fish_meta(bvid))?.aid)
}

/// Find a video in the given favourite folders when the detail endpoint no
/// longer knows it. Deleted entries answer 62002, but the folder list still
/// carries their aid, which is enough for a direct list delete. Returns the
/// aid and every folder that currently lists the video.
fn favorite_aid_in_folders(
    session: &Session,
    folders: &[FavFolderState],
    bvid: &str,
) -> Result<Option<(i64, Vec<FavFolderState>)>> {
    let wanted = bvid.trim();
    if wanted.is_empty() {
        return Ok(None);
    }
    let mut aid = 0i64;
    let mut hits = Vec::new();
    for folder in folders {
        if folder.count == 0 {
            continue;
        }
        let pages = ((folder.count as u64 + 19) / 20).clamp(1, 200) as u32;
        for page in 1..=pages {
            let (items, has_more) = runtime().block_on(session.fav_items(folder.id, page))?;
            if items.is_empty() {
                break;
            }
            if let Some(item) = items
                .iter()
                .find(|item| item.aid > 0 && item.bvid.eq_ignore_ascii_case(wanted))
            {
                if aid == 0 {
                    aid = item.aid as i64;
                }
                if item.aid as i64 == aid {
                    hits.push(folder.clone());
                }
                break;
            }
            if !has_more {
                break;
            }
        }
    }
    Ok((aid > 0).then_some((aid, hits)))
}

/// Resolve the aid for one favourite change and apply it. A deleted video has
/// no detail record, so a pure removal falls back to the folder list and
/// deletes the resource directly instead of giving up on 62002.
fn resolve_favorite_change(
    session: &Session,
    state: &AgentRunState,
    bvid: &str,
    folders: &[FavFolderState],
    target: &[FavFolderState],
    mode: &str,
) -> Result<(i64, FavoriteChange)> {
    match favorite_aid(session, state, bvid) {
        Ok(aid) => Ok((aid, apply_favorite_change(session, aid, target, mode)?)),
        Err(detail_error) => {
            let scan: &[FavFolderState] = if mode == "remove" && !target.is_empty() {
                target
            } else {
                folders
            };
            let Some((aid, hits)) = favorite_aid_in_folders(session, scan, bvid)? else {
                return Err(detail_error);
            };
            if mode == "add" || (mode == "set" && !target.is_empty()) {
                bail!("视频 {bvid} 已失效，只能取消收藏");
            }
            let mut removed = Vec::new();
            for folder in hits {
                runtime().block_on(session.fav_batch_delete(folder.id, &[aid]))?;
                removed.push(folder);
            }
            Ok((aid, FavoriteChange {
                added: Vec::new(),
                removed,
            }))
        }
    }
}

/// Apply one exact/add/remove membership change. `set` is a true overwrite:
/// the target folders become the video's complete favourite membership.
fn apply_favorite_change(
    session: &Session,
    aid: i64,
    target: &[FavFolderState],
    mode: &str,
) -> Result<FavoriteChange> {
    if aid <= 0 {
        bail!("收藏需要有效的 aid");
    }
    let current_states = runtime().block_on(session.fav_folders_all(aid))?;
    let current: Vec<FavFolderState> = current_states
        .iter()
        .filter(|folder| folder.member == Some(true))
        .cloned()
        .collect();
    // If the picker did not report membership for every folder, confirm the
    // total from fav_state before deleting anything. A mismatch means we could
    // leave an unknown folder behind, so the overwrite is refused.
    if current_states.iter().any(|folder| folder.member.is_none()) {
        let (_, count) = runtime().block_on(session.fav_state(aid))?;
        if count.max(0) as usize != current.len() {
            bail!("无法确认该视频当前所在的收藏夹，未做覆盖修改；请稍后重试");
        }
    }
    let current_ids: HashSet<i64> = current.iter().map(|folder| folder.id).collect();
    let target_ids: HashSet<i64> = target.iter().map(|folder| folder.id).collect();
    let (added, removed) = match mode {
        "add" => (
            target
                .iter()
                .filter(|folder| !current_ids.contains(&folder.id))
                .cloned()
                .collect::<Vec<_>>(),
            Vec::new(),
        ),
        "remove" => {
            let removed = if target.is_empty() {
                current.clone()
            } else {
                current
                    .iter()
                    .filter(|folder| target_ids.contains(&folder.id))
                    .cloned()
                    .collect::<Vec<_>>()
            };
            (Vec::new(), removed)
        }
        "set" => (
            target
                .iter()
                .filter(|folder| !current_ids.contains(&folder.id))
                .cloned()
                .collect::<Vec<_>>(),
            current
                .iter()
                .filter(|folder| !target_ids.contains(&folder.id))
                .cloned()
                .collect::<Vec<_>>(),
        ),
        other => bail!("不支持的收藏操作：{other}"),
    };
    let add_ids: Vec<i64> = added.iter().map(|folder| folder.id).collect();
    let del_ids: Vec<i64> = removed.iter().map(|folder| folder.id).collect();
    if !add_ids.is_empty() || !del_ids.is_empty() {
        runtime().block_on(session.fav_deal(aid, &add_ids, &del_ids))?;
    }
    Ok(FavoriteChange { added, removed })
}



/// One live step row (metadata / subtitle / outline / comments / frames).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FishStepView {
    pub id: String,
    pub label: String,
    /// `running` | `ok` | `skipped` | `failed`.
    pub state: String,
    /// Ok detail or skip/failure reason.
    pub detail: String,
    pub ms: u64,
    pub bytes: u64,
    pub tokens: u64,
}

/// The live watch-plan of the video the fish is working on. The UI shows this
/// as a checklist with cost and coverage, so "current video" is not the only
/// signal the owner gets.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FishProgressView {
    pub bvid: String,
    pub title: String,
    /// 1-based position of the running/finished step.
    pub index: usize,
    pub total: usize,
    /// `running` | `done` | `cancelled` | `error`.
    pub state: String,
    /// One line for the running step (`画面 3/8 张`) or the final summary.
    pub note: String,
    pub steps: Vec<FishStepView>,
    /// Index into `steps` while one step is in flight.
    pub current: Option<usize>,
    pub coverage: f64,
    pub cost_ms: u64,
    pub cost_bytes: u64,
    pub cost_tokens: u64,
}

/// One queue row that stopped with an error. The overview shows these verbatim
/// so the owner can act (retry / clear) without opening `fish.db`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct QueueError {
    pub bvid: String,
    pub title: String,
    pub attempts: i64,
    pub last_error: String,
    pub updated_at: i64,
}

/// One stored verdict, flattened with the video it belongs to.
#[derive(Clone, Debug, Default, Serialize)]
pub struct VerdictView {
    pub bvid: String,
    pub title: String,
    pub up_name: String,
    pub cover: String,
    pub score: f64,
    pub verdict: String,
    pub one_line: String,
    pub reasons: Vec<String>,
    pub tags: Vec<String>,
    pub quote: String,
    /// Unix seconds.
    pub at: i64,
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// 看片证据：channels / coverage / cost / per-step detail.
    pub evidence: Evidence,
}

/// One rating dimension for a single-video report (知识性 / 乐趣 / 信息密度 …).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ActiveDimension {
    pub name: String,
    pub score: f64,
}

/// One "why this matters / watch this part" point inside an active finding.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ActiveHighlight {
    pub at: String,
    pub title: String,
    pub kind: String,
    pub why: String,
    /// 分段报告里这一段的核心内容；旧的“重点”卡片留空。
    pub summary: String,
    /// 分段报告里这一段的 0-10 分；旧的“重点”卡片为 0。
    pub score: f64,
}

/// One active-mode discovery card. These are written by the background patrol
/// loop and read by the standalone Agent window.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ActiveFinding {
    pub id: i64,
    pub bvid: String,
    pub title: String,
    pub up_name: String,
    pub cover: String,
    pub score: f64,
    pub verdict: String,
    pub one_line: String,
    pub why_you: String,
    /// Per-dimension scores from the single-video prompts. The patrol/ranking
    /// prompts leave this empty and keep their single score.
    pub dimensions: Vec<ActiveDimension>,
    pub highlights: Vec<ActiveHighlight>,
    pub best_segment: String,
    pub time_cost_min: u32,
    pub risks: Vec<String>,
    pub tags: Vec<String>,
    pub confidence: f64,
    pub created_at: i64,
    /// `new` | `saved` | `ignored`.
    pub status: String,
}

/// One persisted 主动 analysis run in the history list.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ActiveRunSummary {
    pub id: i64,
    /// `fast` | `agent`.
    pub mode: String,
    pub bvid: String,
    pub title: String,
    pub up_name: String,
    pub cover: String,
    pub score: f64,
    pub verdict: String,
    pub one_line: String,
    /// `done` | `empty` | `error`.
    pub state: String,
    pub created_at: i64,
}

/// Aggregate view of the last `days` days (`0` = everything).
///
/// The Slint app reads [`FishEngine::dashboard`] instead; `biibiagent-core` exposes
/// this flat window so a native page can show one range without the 3-window
/// board.
#[derive(Clone, Debug, Serialize)]
#[allow(dead_code)] // used by `biibiagent-core`; the legacy app uses `dashboard`
pub struct FishStats {
    pub watched: u32,
    pub recommend: u32,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub top_tags: Vec<(String, u32)>,
    /// Bucket `i` counts verdicts whose score rounds to `i` (`0..=10`).
    pub score_histogram: [u32; 11],
}

/// The four numbers one window shows: how many videos were judged, how they
/// split, and what they cost. `Default` is the all-zero window, which is what
/// a fresh install renders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FishCounts {
    pub watched: u32,
    pub recommend: u32,
    pub skip: u32,
    pub maybe: u32,
    pub tokens_in: u64,
    pub tokens_out: u64,
}

impl FishCounts {
    /// Total tokens spent (in + out), the number the header prints as `1.2k tok`.
    pub fn tokens(&self) -> u64 {
        self.tokens_in.saturating_add(self.tokens_out)
    }
}

/// Everything the 鱼缸 header shows: **today** (local midnight → now) is the
/// number the owner acts on; 7 and 30 days are the small print beside it.
///
/// Windows are local *calendar* days, not rolling 24h blocks: "今日 3 条" has to
/// mean the same thing as the 今天 section of the history, otherwise the two
/// disagree for a few hours around midnight.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FishDashboard {
    pub today: FishCounts,
    pub week: FishCounts,
    pub month: FishCounts,
    pub top_tags: Vec<(String, u32)>,
    pub score_histogram: [u32; 11],
}

/// One day's worth of history, newest verdict first.
#[derive(Clone, Debug, Default, Serialize)]
pub struct FishDayGroup {
    /// Local day number (days since the Unix epoch in local time).
    pub day: i64,
    /// `今天 · 3 条` / `昨天 · 5 条` / `10-24 周六 · 2 条`.
    pub label: String,
    pub rows: Vec<VerdictView>,
}

impl FishDayGroup {
    pub fn count(&self) -> usize {
        self.rows.len()
    }
}

/// What a 清空 left behind, printed by the UI and logged as
/// `fish clear queue=… verdicts_kept=…`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ClearReport {
    /// Queue rows deleted (pending / running / error).
    pub cleared: usize,
    /// Verdict rows still in the database: history is never touched.
    pub verdicts_kept: usize,
}

impl Default for FishStats {
    fn default() -> Self {
        FishStats {
            watched: 0,
            recommend: 0,
            tokens_in: 0,
            tokens_out: 0,
            top_tags: Vec::new(),
            score_histogram: [0; 11],
        }
    }
}

/// Callback invoked after every state change, for a UI that does not poll.
pub type SnapshotHook = Arc<dyn Fn(FishSnapshot) + Send + Sync>;

/// Push-style per-step callback (metadata / subtitle / outline / comments /
/// frames). Fired on the engine worker thread; the snapshot's `progress`
/// field carries the same data for polling UIs.
pub type StepHook = Arc<dyn Fn(FishProgressView) + Send + Sync>;
/// Push-style notification when one persisted conversation changes. Receives
/// the chat id (e.g. `sidebar-<bvid>`) and a monotonic history revision.
pub type HistoryHook = Arc<dyn Fn(&str, u64) + Send + Sync>;

// ---------------------------------------------------------------------------
// Engine internals
// ---------------------------------------------------------------------------

/// How the worker gets its signals. `Stub` is the offline mode used by the
/// mock-server test; production always uses `Live`.
#[derive(Clone)]
enum Signals {
    Live(Arc<Session>),
}

/// Everything the worker reads from `settings.json`, snapshotted per run so a
/// mid-run settings edit never half-applies.
#[derive(Clone, Debug)]
struct EngineConfig {
    key: String,
    model: String,
    instruction: String,
    budget_videos: u32,
    interval_ms: u64,
    /// Keep the worker alive when the queue empties; the page's auto-filler
    /// feeds it the next random unwatched video.
    autofill: bool,
    endpoint: String,
    /// 看片力度 + 视觉参数，passed to `fishwatch` unchanged.
    watch: WatchConfig,
}

impl EngineConfig {
    fn from_settings(settings: &Settings) -> Self {
        let legacy_model = settings::normalise_fish_model(&settings.fish_model);
        let legacy_key = settings.deepseek_key.trim().to_string();
        let gateway = std::env::var("BIIBIIAGENT_PROVIDER_GATEWAY")
            .ok()
            .map(|value| value.trim().trim_end_matches('/').to_string())
            .filter(|value| !value.is_empty());
        let (key, model, endpoint) = if let Some(base) = gateway.as_deref() {
            // Electron owns the multi-provider runtime and exposes one local
            // OpenAI-compatible gateway. The gateway always resolves a usable
            // provider (saved provider/model, legacy key, or the built-in HKL
            // trial fallback), so the engine only needs a gateway model label.
            let endpoint = format!("{base}/chat/completions");
            let display = if settings::provider_state_exists() {
                match settings::provider_active() {
                    Some(active) if active.usable => {
                        if !active.model_name.trim().is_empty() {
                            active.model_name
                        } else if !active.model_id.trim().is_empty() {
                            active.model_id
                        } else {
                            legacy_model.clone()
                        }
                    }
                    _ => "DefaultModel".to_string(),
                }
            } else if !legacy_key.is_empty() {
                legacy_model.clone()
            } else {
                "DefaultModel".to_string()
            };
            ("provider-gateway".to_string(), display, endpoint)
        } else {
            // Standalone engine/QA override: direct OpenAI-chat endpoint.
            let endpoint = std::env::var("BIIBIIAGENT_MODEL_ENDPOINT")
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| OPENCODE_GO_URL.to_string());
            (legacy_key.clone(), legacy_model.clone(), endpoint)
        };
        EngineConfig {
            key: key.clone(),
            model: model.clone(),
            instruction: settings::normalise_fish_instruction(&settings.fish_instruction),
            budget_videos: settings::normalise_fish_budget(settings.fish_budget_videos),
            interval_ms: settings::normalise_fish_interval(settings.fish_interval_ms),
            autofill: settings.fish_autofill,
            endpoint: endpoint.clone(),
            watch: watch_config_from_settings(settings, &key, &model, &endpoint),
        }
    }

    /// The per-run config with the current online state. The step selection was
    /// snapshotted in [`EngineConfig::from_settings`], so a mid-run settings
    /// edit only applies to the next video.
    fn watch_config(&self, online: bool) -> WatchConfig {
        let mut watch = self.watch.clone();
        watch.online = online;
        watch.deepseek = DeepseekOptions {
            key: self.key.clone(),
            model: self.model.clone(),
            endpoint: self.endpoint.clone(),
        };
        watch
    }
}

/// Expand the owner's tier/switches into a watch config. `fish_tier < 5` is a
/// preset: its six stored switches are ignored, so a hand-edited file can never
/// hold a tier that disagrees with its switches. The 自定义 tier uses them, and
/// an all-off selection is repaired to T1 (a run with no steps has no evidence).
fn watch_config_from_settings(
    settings: &Settings,
    key: &str,
    model: &str,
    endpoint: &str,
) -> WatchConfig {
    let tier = settings::normalise_fish_tier(settings.fish_tier);
    let mut selection = if tier < settings::FISH_TIER_CUSTOM {
        StepSelection::for_tier(tier)
    } else {
        StepSelection {
            meta: settings.fish_step_meta,
            subtitle: settings.fish_step_subtitle,
            outline: settings.fish_step_outline,
            comments: settings.fish_step_comments,
            frames: settings.fish_step_frames,
        }
    };
    if selection.is_empty() {
        selection = StepSelection::for_tier(1);
    }
    WatchConfig {
        selection,
        online: false,
        vision: VisionOptions {
            detail: settings::normalise_fish_vision_detail(&settings.fish_vision_detail),
            interval_s: settings::normalise_fish_frame_interval(settings.fish_frame_interval_s)
                as u64,
            ..VisionOptions::default()
        },
        deepseek: DeepseekOptions {
            key: key.to_string(),
            model: model.to_string(),
            endpoint: endpoint.to_string(),
        },
        work_dir: std::env::temp_dir().join("biibiagent-fishwatch"),
        ffmpeg: {
            let candidate = crate::paths::ffmpeg_dir().join(if cfg!(windows) {
                "ffmpeg.exe"
            } else {
                "ffmpeg"
            });
            if candidate.is_file() {
                candidate.to_string_lossy().into_owned()
            } else {
                "ffmpeg".to_string()
            }
        },
    }
}

/// The watch config for the UI thread (settings panel / model status), without
/// opening a session. Kept beside the engine's own expansion so both agree.
pub fn watch_config(prefs: &Settings) -> WatchConfig {
    let model = settings::normalise_fish_model(&prefs.fish_model);
    watch_config_from_settings(prefs, prefs.deepseek_key.trim(), &model, OPENCODE_GO_URL)
}

/// Everything the knowledge extractor reads for one poster feedback. The
/// engine passes the already-rendered poster text and the explicit verdict so
/// the model can separate user preferences from content facts.
#[derive(Clone, Debug, Default)]
pub struct KnowledgeExtractionInput {
    pub title: String,
    pub summary: String,
    pub tags: Vec<String>,
    pub content_type: String,
    pub content: String,
    /// Takeaways / recipe / game steps / appreciation, already flattened by
    /// the caller. Keeps the extractor focused on the usable result.
    pub key_results: String,
    pub verdict: String,
    pub rating: u8,
    pub likes: Vec<String>,
    pub dislikes: Vec<String>,
    pub comment: String,
}

/// One fact extracted for knowledge bases. `title` is the card heading,
/// `fact` the standalone statement, `note` the evidence / explanation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KnowledgeFact {
    pub title: String,
    pub fact: String,
    pub note: String,
}

/// Facts extracted from one poster evaluation, already separated into the two
/// knowledge bases: `profile` is user preference knowledge, `video` is
/// reusable video-content knowledge.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct KnowledgeFacts {
    #[serde(default)]
    pub profile: Vec<KnowledgeFact>,
    #[serde(default)]
    pub video: Vec<KnowledgeFact>,
}

impl KnowledgeFacts {
    pub fn is_empty(&self) -> bool {
        self.profile.is_empty() && self.video.is_empty()
    }

    pub fn total(&self) -> usize {
        self.profile.len() + self.video.len()
    }
}

fn parse_extracted_knowledge(value: &serde_json::Value) -> Result<KnowledgeFacts> {
    let mut seen = HashSet::new();
    let mut facts = KnowledgeFacts {
        profile: parse_knowledge_fact_array(value.get("profile"), 4, &mut seen),
        video: parse_knowledge_fact_array(value.get("video"), 6, &mut seen),
    };
    // Older extraction prompts returned one mixed `facts` array. Keep that
    // shape usable and classify each fact into the right knowledge base.
    if facts.is_empty() {
        if let Some(items) = value.get("facts").and_then(|facts| facts.as_array()) {
            for item in items {
                let Some(fact) = knowledge_fact_from_json(item) else {
                    continue;
                };
                if !seen.insert(fact.fact.clone()) {
                    continue;
                }
                if crate::knowledge::looks_like_profile_text(&fact.title, &fact.fact) {
                    if facts.profile.len() < 4 {
                        facts.profile.push(fact);
                    }
                } else if facts.video.len() < 6 {
                    facts.video.push(fact);
                }
            }
        }
    }
    if facts.is_empty() {
        bail!("模型没有提取出可用的事实知识");
    }
    Ok(facts)
}

fn parse_knowledge_fact_array(
    items: Option<&serde_json::Value>,
    limit: usize,
    seen: &mut HashSet<String>,
) -> Vec<KnowledgeFact> {
    let mut facts = Vec::new();
    let Some(items) = items.and_then(|value| value.as_array()) else {
        return facts;
    };
    for item in items {
        let Some(fact) = knowledge_fact_from_json(item) else {
            continue;
        };
        if !seen.insert(fact.fact.clone()) {
            continue;
        }
        facts.push(fact);
        if facts.len() >= limit {
            break;
        }
    }
    facts
}

fn knowledge_fact_from_json(item: &serde_json::Value) -> Option<KnowledgeFact> {
    let fact = item
        .get("fact")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .trim();
    if fact.is_empty() {
        return None;
    }
    let fact = clip(fact, 140);
    let title = item
        .get("title")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .trim();
    let note = item
        .get("note")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .trim();
    Some(KnowledgeFact {
        title: if title.is_empty() {
            clip(&fact, 24)
        } else {
            clip(title, 40)
        },
        fact,
        note: clip(note, 200),
    })
}

/// One manual tool invocation, as the 养鱼 工具台 renders it.
#[derive(Clone, Debug, Serialize)]
pub struct ToolRunView {
    pub id: String,
    pub label: String,
    /// `ok` | `skipped` | `failed`.
    pub state: String,
    pub reason: String,
    pub detail: String,
    /// Material excerpt the step actually produced (subtitle text, comments,
    /// outline, frame observations, …). Empty when the step produced none.
    pub preview: String,
    pub ms: u64,
    pub bytes: u64,
    pub tokens: u64,
    pub bvid: String,
    pub cid: u64,
}

/// Run exactly one watch step for a video, outside the queue. This is the
/// backend of the 工具台: it uses the same `make_step` factory and the same
/// `WatchRun` executor, so a manual result is byte-for-byte what the agent
/// would see.
pub async fn run_tool(
    session: Arc<Session>,
    mut config: WatchConfig,
    id: &str,
    bvid: &str,
    cid: u64,
) -> Result<ToolRunView> {
    let step = StepId::from_str(id).ok_or_else(|| anyhow!("未知工具：{id}"))?;
    let bvid = bvid.trim();
    if bvid.is_empty() {
        bail!("缺少 bvid");
    }
    let info = session
        .fish_meta(bvid)
        .await
        .with_context(|| format!("读取视频信息失败：{bvid}"))?;
    let cid = if cid > 0 { cid } else { info.cid };
    if cid == 0 {
        bail!("视频没有可用的 cid");
    }
    let meta = Meta {
        bvid: bvid.to_string(),
        cid,
        aid: info.aid,
        title: info.title,
        up_mid: info.up_mid,
        up_name: info.up_name,
        duration_s: info.duration_s,
        view: info.view,
        pub_ts: info.pub_ts,
        cover: info.cover,
        tname: info.tname,
        desc: info.desc,
    };
    config.selection = StepSelection::only(step);
    config.online = true;
    let ctx = WatchCtx::new(config, meta).with_session(session);
    let run = WatchRun::new(ctx);
    let timeout = run.timeout();
    let outcome = tokio::time::timeout(timeout, run.execute())
        .await
        .map_err(|_| anyhow!("工具调用超时（{}s）", timeout.as_secs()))?;
    let record = outcome
        .evidence
        .steps
        .iter()
        .find(|row| row.id == step.as_str())
        .cloned()
        .ok_or_else(|| anyhow!("工具没有返回结果"))?;
    Ok(ToolRunView {
        id: step.as_str().to_string(),
        label: step.label().to_string(),
        state: record.state,
        reason: record.reason,
        detail: record.detail,
        preview: tool_preview(step, &outcome.gathered),
        ms: record.ms,
        bytes: record.bytes,
        tokens: record.tokens,
        bvid: bvid.to_string(),
        cid,
    })
}

/// Human-readable material excerpt for the tool tester. Deliberately bounded:
/// the panel shows a sample, not a 90-minute transcript.
fn tool_preview(id: StepId, gathered: &Gathered) -> String {
    let text = match id {
        StepId::Meta => format!(
            "{} · {} · {} · {} 播放 · {}\n{}",
            gathered.meta.title,
            gathered.meta.up_name,
            mmss(gathered.meta.duration_s),
            gathered.meta.view,
            if gathered.meta.tname.is_empty() {
                "未知分区"
            } else {
                &gathered.meta.tname
            },
            clip(&gathered.meta.desc, 900)
        ),
        StepId::Subtitle => {
            let source = if gathered.transcript_source.trim().is_empty() {
                "未知来源"
            } else {
                gathered.transcript_source.as_str()
            };
            format!(
                "来源：{source} · {} 字 · {} 段\n{}",
                gathered.transcript.chars().count(),
                gathered.transcript_segments.len(),
                clip(&gathered.transcript, 1800)
            )
        }
        StepId::Outline => {
            let mut out = String::new();
            for section in gathered.outline.iter().take(12) {
                out.push_str(&format!("{} {}\n", mmss(section.timestamp), section.title));
                for point in section.points.iter().take(3) {
                    out.push_str(&format!("  · {}\n", point.content));
                }
            }
            out
        }
        StepId::Comments => {
            let mut out = String::new();
            for comment in gathered.comments.iter().take(10) {
                out.push_str(&format!("{} 赞 · {}\n", comment.like, comment.text));
            }
            for peak in gathered.danmaku.iter().take(3) {
                out.push_str(&format!(
                    "弹幕 {} · {} 条 · {}\n",
                    mmss(peak.minute as u64 * 60),
                    peak.count,
                    peak.sample
                ));
            }
            out
        }
        StepId::Frames => gathered
            .frames
            .as_ref()
            .map(|frames| {
                format!(
                    "{} 帧 / 每 {}s · 图片 {} 字节 · {} tok\n{}",
                    frames.frames,
                    frames.interval_s,
                    frames.image_bytes,
                    frames.tokens,
                    clip(&frames.observations, 1800)
                )
            })
            .unwrap_or_default(),
    };
    if text.trim().is_empty() {
        "（本次没有拿到材料）".to_string()
    } else {
        text
    }
}

/// One queue row the worker picked up.
#[derive(Clone, Debug)]
struct Job {
    bvid: String,
    title: String,
    attempts: i64,
}

/// Single-step debug gate. The worker parks here at the top of every model
/// turn; the UI releases one permit per click. A permit left over from Start
/// lets the first turn run immediately.
#[derive(Debug, Default)]
struct StepGate {
    waiting: bool,
    permit: bool,
}

/// The text material of one video, gathered once and then used for the prompt,
/// the `signals` row and the verdict.
#[derive(Clone, Debug, Default)]
struct Materials {
    bvid: String,
    cid: u64,
    aid: i64,
    title: String,
    up_mid: u64,
    up_name: String,
    duration_s: u64,
    view: u64,
    pub_ts: i64,
    cover: String,
    tname: String,
    desc: String,
    summary: String,
    outline: Vec<crate::bilibili::OutlineSection>,
    transcript: String,
    /// `official` (Bilibili's AI transcript) or `none`.
    transcript_source: String,
    comments: Vec<StoredComment>,
    danmaku: Vec<Peak>,
    conclusion_code: i32,
    /// Sampled-frame observations from DeepSeek vision (phase 3). Empty when
    /// the frames step did not run.
    frame_observations: String,
    /// Blind-spot sentence from `fishwatch::coverage`.
    coverage_note: String,
}

/// One top comment kept as material.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct StoredComment {
    like: u64,
    text: String,
}

/// One busy danmaku minute.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Peak {
    minute: u32,
    count: u32,
    sample: String,
}

/// A parsed model answer (before it is written to the database).
#[derive(Clone, Debug, Default)]
struct ParsedVerdict {
    score: f64,
    verdict: String,
    one_line: String,
    reasons: Vec<String>,
    tags: Vec<String>,
    quote: String,
}

/// Raw DeepSeek answer plus the usage numbers it reported.
struct Asked {
    content: String,
    /// The model's reasoning text, when the endpoint returns it. Kept for the
    /// 主动 page's thinking row; the chat endpoint already returns this.
    reasoning: String,
    tokens_in: u64,
    tokens_out: u64,
    tokens_cached: u64,
    cost_cny: f64,
    /// The raw response body (pretty printed when it is valid JSON).
    response: String,
}

/// One assistant turn from the tool-calling endpoint.
struct AgentAsk {
    content: String,
    reasoning: String,
    tool_calls: Vec<AgentToolCall>,
    tokens_in: u64,
    tokens_out: u64,
    tokens_cached: u64,
    cost_cny: f64,
    /// Pretty raw response for the transcript.
    response: String,
}

#[derive(Clone, Debug, Default)]
struct AgentToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Streaming callbacks for one model request. The callback receives the raw
/// reasoning / content deltas as they arrive from the SSE stream.
struct AskStream<'a> {
    on_delta: &'a mut (dyn FnMut(&str, &str) + Send),
}

/// One watched segment, kept for the verdict's evidence.
#[derive(Clone)]
struct AgentClipRecord {
    start_s: u64,
    end_s: u64,
    subtitles: usize,
    danmaku: usize,
    frames: usize,
    sheets: usize,
    subtitle_text: String,
    danmaku_sample: String,
}

/// Mutable state of one agent video. Reset for every rate_video.
/// Cloned per tool call so one turn's parallel tools never share `&mut`.
#[derive(Clone)]
struct AgentRunState {
    opened: Option<OpenedVideo>,
    movie: Option<MovieSource>,
    /// BVID the cached full movie belongs to. `watch_clip` is an independent
    /// tool, so switching its target must never reuse another video's file.
    movie_bvid: String,
    work_dir: PathBuf,
    clip_count: usize,
    clips: Vec<AgentClipRecord>,
    network_bytes: u64,
    system_prompt: String,
    user_prompt: String,
    total_in: u64,
    total_out: u64,
    rate: Option<ParsedVerdict>,
    no_candidates: bool,
    /// True for a conversational turn; avoids mutating the old queue table.
    chat: bool,
}

/// One conversational Agent session. The API messages and the tool state are
/// kept across user turns, so "open that video" then "watch the first minute"
/// works without repeating the context.
struct ChatSession {
    /// Stable id of this conversation in the `chats` table.
    id: String,
    /// First user line, shown in the standalone Agent conversation list.
    title: String,
    messages: Vec<serde_json::Value>,
    tools: AgentRunState,
    work_dir: PathBuf,
    /// Stable OpenCode Go routing id for every turn of this conversation.
    session: String,
    /// Cumulative usage for this conversation. The live AgentView carries the
    /// same numbers, but these survive save/restore and feed the chat list.
    tokens_cached: u64,
    cost_cny: f64,
    /// Sum of model request durations, excluding idle time between messages.
    model_ms: u64,
}

/// One persisted conversation. The API messages and the visible transcript
/// travel together so switching back restores both what the model remembers
/// and what the owner sees.
#[derive(Serialize, Deserialize, Default, Clone)]
#[serde(default)]
struct SavedChat {
    id: String,
    title: String,
    agent: AgentView,
    messages: Vec<serde_json::Value>,
    opened: Option<OpenedVideo>,
    work_dir: String,
    session: String,
    tokens_in: u64,
    tokens_out: u64,
    tokens_cached: u64,
    cost_cny: f64,
    model_ms: u64,
    /// Contact-sheet key -> file path, so a restored transcript can still load
    /// the images its tool rows reference.
    images: HashMap<String, String>,
    /// Structured sidebar overview/clips for this video. It lets the AI sidebar
    /// paint the saved conversation immediately after an app restart, before
    /// any model call runs. Older entries omit it; their rendered overview is
    /// parsed back into the same shape on read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sidebar_bundle: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct ChatMeta {
    id: String,
    title: String,
    created_at: i64,
    updated_at: i64,
    message_count: i64,
    tokens_in: u64,
    tokens_out: u64,
    tokens_cached: u64,
    cost_cny: f64,
    model_ms: u64,
}

/// Checkpoint saved at a clean round boundary when the video window closes.
/// The next time the same video opens, the Agent loop resumes from these
/// messages and counters instead of restarting the analysis.
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default)]
struct SidebarPausedRun {
    bvid: String,
    /// "draft", "final_generation", or "final_enrich".
    stage: String,
    step_prefix: String,
    run_tag: String,
    state_key: String,
    turn_offset: usize,
    turns: usize,
    mutated: bool,
    turn_log: Vec<String>,
    last_content: String,
    completion_corrected: bool,
    watch_clip_seen: Vec<(String, u64)>,
    messages: Vec<serde_json::Value>,
    draft_text: String,
    saved_at_ms: i64,
}

/// The native player window the Agent is currently watching with the owner.
/// `watch_tick` keeps the playhead fresh; tools read this to resolve the
/// window id and video without asking the model to invent either.
#[derive(Clone, Debug, Default, Serialize)]
pub struct WatchBinding {
    pub player_id: String,
    pub bvid: String,
    pub title: String,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub paused: bool,
    pub updated_at: i64,
}

/// One scheduled moment in the watch timeline. The UI fires cues against the
/// live playhead; the engine only stores them so tools and the window agree.
#[derive(Clone, Debug, Default, Serialize)]
pub struct WatchCue {
    pub id: String,
    pub player_id: String,
    pub at_s: f64,
    pub kind: String,
    pub text: String,
    pub start_s: f64,
    pub end_s: f64,
    pub confidence: f64,
    pub status: String,
    pub created_at: i64,
}

/// What one tool call produced for the transcript and the model.
struct AgentToolOutcome {
    /// JSON/text handed back in the `tool` message.
    content: String,
    /// Pretty JSON shown in the expanded transcript row.
    output: String,
    summary: String,
    images: Vec<AgentImageView>,
    bytes: u64,
    /// Set by rate_video.
    rate: Option<ParsedVerdict>,
}

/// Read-only tools share the same transcript shape: a pretty JSON payload and
/// one compact summary line.
fn plain_tool_outcome(output: serde_json::Value, summary: impl Into<String>) -> AgentToolOutcome {
    let text = pretty_json(&output);
    AgentToolOutcome {
        content: text.clone(),
        output: text,
        summary: summary.into(),
        images: Vec::new(),
        bytes: 0,
        rate: None,
    }
}

/// Only observation tools are retried. Never retry a write action: a timeout
/// after the server accepted a DM/like/favourite would duplicate it.
fn tool_retryable(name: &str) -> bool {
    matches!(
        name,
        "list_videos"
            | "open_video"
            | "subtitles"
            | "danmaku"
            | "comments"
            | "watch_clip"
            | "search_videos"
            | "search_users"
            | "browse"
            | "up_info"
            | "up_videos"
            | "related_videos"
            | "search_in_video"
            | "video_peaks"
            | "history"
            | "favorites"
            | "favorites_audit"
            | "dynamic"
            | "messages"
            | "dm_sessions"
            | "dm_thread"
            | "player_now"
            | "my_followings"
            | "web_search"
            | "watch_stats"
    )
}

/// Retry transient model failures (network, timeout, 429 and 5xx) but do not
/// hammer a malformed request or an unauthorized key.
fn model_error_retryable(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}").to_lowercase();
    if text.contains("http 400")
        || text.contains("http 401")
        || text.contains("http 403")
        || text.contains("http 404")
    {
        return false;
    }
    if text.contains("解析失败") || text.contains("密钥") || text.contains("api key") {
        return false;
    }
    true
}

/// One video snapshot handed to [`FishEngine::rec_record`] when the Agent
/// presents a recommendation group to the owner.
#[derive(Clone, Debug, Default)]
struct RecInput {
    bvid: String,
    title: String,
    up_name: String,
    cover: String,
    duration_s: u64,
    tags: Vec<String>,
    reason: String,
}

/// Latest watch progress read from `watch_progress.json` for one BVID.
#[derive(Clone, Copy, Debug)]
struct WatchMark {
    position_ms: u64,
    progress: f64,
    updated_at: i64,
}

/// The 养鱼 engine. Build it once via [`FishEngine::open`] and share the `Arc`.
/// Mirror one conversation transcript into the normalized SQLite chat tables.
/// Only rows whose payload changed are written; every change bumps the chat's
/// sync revision so frontends can poll deltas from the database.
fn sync_chat_messages_db(
    db: &mut Connection,
    chat_id: &str,
    agent: &AgentView,
    updated_at: i64,
) -> Result<()> {
    if chat_id.trim().is_empty() {
        return Ok(());
    }
    let mut meta_agent = agent.clone();
    meta_agent.steps.clear();
    let meta = serde_json::to_string(&meta_agent).unwrap_or_else(|_| "{}".to_string());
    let (old_rev, old_meta, old_order, old_rows): (i64, String, Vec<String>, HashMap<String, String>) = {
        let rev_meta = db
            .query_row(
                "SELECT rev, meta FROM chat_sync WHERE chat_id=?1",
                params![chat_id],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?
            .unwrap_or((0, String::new()));
        let mut order = Vec::new();
        let mut rows = HashMap::new();
        let mut stmt = db.prepare(
            "SELECT step_id, payload FROM chat_messages WHERE chat_id=?1 ORDER BY ord ASC, step_id ASC",
        )?;
        let mapped = stmt.query_map(params![chat_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        for item in mapped {
            let (id, payload) = item?;
            order.push(id.clone());
            rows.insert(id, payload);
        }
        (rev_meta.0, rev_meta.1, order, rows)
    };
    let mut cur_order = Vec::with_capacity(agent.steps.len());
    let mut cur_rows = HashMap::with_capacity(agent.steps.len());
    for (index, step) in agent.steps.iter().enumerate() {
        let id = if step.id.trim().is_empty() {
            format!("step-{index}")
        } else {
            step.id.clone()
        };
        let payload = serde_json::to_string(step).unwrap_or_else(|_| "{}".to_string());
        cur_rows.insert(id.clone(), payload);
        cur_order.push(id);
    }
    let mut changed: Vec<String> = Vec::new();
    for (id, payload) in &cur_rows {
        if old_rows.get(id).map(|old| old != payload).unwrap_or(true) {
            changed.push(id.clone());
        }
    }
    let mut deleted: Vec<String> = Vec::new();
    for id in old_rows.keys() {
        if !cur_rows.contains_key(id) {
            deleted.push(id.clone());
        }
    }
    if changed.is_empty() && deleted.is_empty() && old_meta == meta && old_order == cur_order {
        return Ok(());
    }
    let new_rev = old_rev + 1;
    let tx = db.transaction()?;
    tx.execute(
        "INSERT INTO chat_sync (chat_id, rev, meta, updated_at) VALUES (?1, ?2, ?3, ?4) \
         ON CONFLICT(chat_id) DO UPDATE SET rev=excluded.rev, meta=excluded.meta, \
         updated_at=excluded.updated_at",
        params![chat_id, new_rev, meta, updated_at],
    )?;
    for id in &changed {
        let ord = cur_order.iter().position(|item| item == id).unwrap_or(0) as i64;
        if let Some(payload) = cur_rows.get(id) {
            tx.execute(
                "INSERT INTO chat_messages (chat_id, step_id, ord, rev, payload) \
                 VALUES (?1, ?2, ?3, ?4, ?5) \
                 ON CONFLICT(chat_id, step_id) DO UPDATE SET ord=excluded.ord, \
                 rev=excluded.rev, payload=excluded.payload",
                params![chat_id, id, ord, new_rev, payload],
            )?;
        }
    }
    for id in &deleted {
        tx.execute(
            "DELETE FROM chat_messages WHERE chat_id=?1 AND step_id=?2",
            params![chat_id, id],
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO chat_message_deletes (chat_id, step_id, rev) VALUES (?1, ?2, ?3)",
            params![chat_id, id, new_rev],
        )?;
    }
    tx.commit()?;
    Ok(())
}

pub struct FishEngine {
    db: Mutex<Connection>,
    path: PathBuf,
    config: Mutex<EngineConfig>,
    state: Mutex<FishState>,
    current: Mutex<Option<(String, String)>>,
    /// Live step checklist for the current/most-recent video.
    progress: Mutex<Option<FishProgressView>>,
    /// The same run as the Agent chat transcript (tool / thinking / reply).
    agent: Mutex<Option<AgentView>>,
    /// Contact sheets referenced by the current transcript. Files stay on disk
    /// and the UI loads them by key, so the one-second snapshot poll never
    /// carries megabytes of base64.
    agent_images: Mutex<HashMap<String, PathBuf>>,
    agent_image_seq: AtomicU64,
    /// Monotonic transcript row ids. Parallel tool retries may allocate ids
    /// from several threads, so this must not depend on `steps.len()`.
    agent_step_seq: AtomicU64,
    /// Work directory of the transcript currently on screen. Kept until the
    /// next video starts so its contact sheets stay loadable.
    agent_work_dir: Mutex<Option<PathBuf>>,
    /// Conversational Agent state (API messages + the open video/clips).
    chat: Mutex<Option<ChatSession>>,
    /// Native player window the standalone Agent is currently watching with.
    watch: Mutex<Option<WatchBinding>>,
    /// Cue sheet for that window. The renderer schedules these against the
    /// live playhead; no model thread sleeps waiting for a timestamp.
    watch_cues: Mutex<Vec<WatchCue>>,
    watch_cue_seq: AtomicU64,
    /// True while one `fish-chat` turn is talking to DeepSeek or running tools.
    chat_busy: AtomicBool,
    /// Active patrol loop state (independent from the chat and the legacy fish
    /// worker).
    active_running: AtomicBool,
    active_cancel: Arc<AtomicBool>,
    active_note: Mutex<String>,
    active_current: Mutex<Option<(String, String)>>,
    /// `fast` (one fixed prompt + one model call) or `agent` (tool loop).
    active_mode: Mutex<String>,
    active_found: AtomicU64,
    active_skipped: AtomicU64,
    /// Chat-style transcript for the current patrol video.
    active_trace: Mutex<Option<AgentView>>,
    /// Token / cost totals for the current patrol run.
    active_usage: Mutex<ActiveUsage>,
    /// Markdown report of the current or most recent 热门分析 run.
    active_report: Mutex<Option<String>>,
    /// Last time `progress` was pushed to the snapshot hook (throttle).
    last_progress_publish: Mutex<Option<Instant>>,
    signals: Mutex<Option<Signals>>,
    hook: Mutex<Option<SnapshotHook>>,
    step_hook: Mutex<Option<StepHook>>,
    /// Monotonic counter bumped whenever a saved conversation changes.
    history_revision: AtomicU64,
    /// Last millisecond timestamp when live Agent rows were mirrored into the
    /// normalized chat_messages table (throttles streaming updates).
    live_sync_ms: AtomicU64,
    /// Conversation id of the AgentView currently mirrored live (set at turn
    /// start / sidebar install because the main chat session is taken out of
    /// `chat` while its worker thread runs).
    live_chat_id: Mutex<String>,
    /// Push-style notification for saved conversation changes (entry id, seq).
    history_hook: Mutex<Option<HistoryHook>>,
    conclusion_gate: Arc<ConclusionGate>,
    paused: AtomicBool,
    /// Set by [`FishEngine::pause`]: finish the current video, take no new one.
    /// [`FishEngine::pause_now`] additionally sets `cancel_current`.
    stop_requested: AtomicBool,
    /// Cooperative cancellation for the current run (vision batch,
    /// DeepSeek request, between watch steps). Shared with `WatchCtx`.
    cancel_current: Arc<AtomicBool>,
    /// Desired worker generation. Bumped by `start`/`stop`; a worker whose
    /// captured generation is older exits without writing anything.
    generation: AtomicU64,
    /// Generation of the live worker (`0` when none).
    worker_generation: AtomicU64,
    /// A `start` arrived while the previous generation was still winding down.
    restart: AtomicBool,
    /// True while a worker thread exists (guards `start` against a second one).
    worker: AtomicBool,
    /// Single-step debug mode for the agent loop.
    debug_steps: AtomicBool,
    step_gate: Mutex<StepGate>,
    step_cv: Condvar,
    /// Whether [`FishEngine::set_instruction`] writes `settings.json`. Tests
    /// must never touch the user's file.
    persist: AtomicBool,
    self_ref: Mutex<Weak<FishEngine>>,
    http: reqwest::Client,
    /// Right-strip AI companion: opened videos and generated bundles are
    /// cached so quick actions do not repeat network/subtitle work.
    sidebar_opened: Mutex<HashMap<String, OpenedVideo>>,
    sidebar_bundles: Mutex<HashMap<String, serde_json::Value>>,
    /// Videos whose sidebar analysis is currently in flight; a second caller
    /// waits for the cached bundle instead of starting a duplicate model call.
    sidebar_inflight: Mutex<Vec<String>>,
    /// Per-video run generation. Every fresh quick pass gets a new token; a
    /// background enrichment loop checks it between turns and discards stale
    /// tool results after a video switch or refresh.
    sidebar_generations: Mutex<HashMap<String, u64>>,
    sidebar_generation_seq: AtomicU64,
    /// BVIDs with a background enrichment task currently attached, mapped to
    /// its generation. Reopening a draft/enriching bundle resumes only when no
    /// loop is already running for that video.
    sidebar_enriching: Mutex<HashMap<String, u64>>,
    /// User messages typed into the history page while a sidebar loop is
    /// active; consumed as the next conversational round once the current round
    /// settles.
    sidebar_pending_says: Mutex<HashMap<String, Vec<String>>>,
    /// Serializes read-modify-write updates of `sidebar-*` history rows so the
    /// streaming loop and a concurrent user interjection cannot overwrite each
    /// other.
    sidebar_history_lock: Mutex<()>,
    /// Generation tokens explicitly stopped by the owner. A cancelled token
    /// fails `sidebar_generation_current` just like a superseded generation.
    sidebar_cancelled: Mutex<HashSet<u64>>,
    /// Videos whose player window closed or moved to another video. Sidebar
    /// analysis loops pause at the next round boundary until the video reopens.
    sidebar_hidden: Mutex<HashSet<String>>,
}

/// Drop guard for `FishEngine::sidebar_inflight`.
struct SidebarAnalyzeGuard<'a> {
    engine: &'a FishEngine,
    bvid: String,
}

impl Drop for SidebarAnalyzeGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut list) = self.engine.sidebar_inflight.lock() {
            list.retain(|item| item != &self.bvid);
        }
    }
}

// ---------------------------------------------------------------------------
// Opening / schema
// ---------------------------------------------------------------------------

impl FishEngine {
    /// Open (or create) `fish.db` beside `settings.json`.
    ///
    /// `BILI_FISH_DB` overrides the path; the QA capture hooks point it at a
    /// scratch database so an injected fixture never lands in the owner's
    /// `fish.db`.
    pub fn open() -> Result<Arc<Self>> {
        let path = std::env::var_os("BILI_FISH_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::paths::root().join(DB_FILE));
        Self::open_at(&path)
    }

    /// Open a database at an explicit path (tests, and a future custom location).
    pub fn open_at(path: &Path) -> Result<Arc<Self>> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)
                    .with_context(|| format!("创建养鱼数据目录失败：{}", dir.display()))?;
            }
        }
        let db = open_db(path)?;
        // A row left in `running` belongs to a previous process that died (crash,
        // kill, power loss). Nothing will ever finish it, and `pop_next` skips
        // it, so the queue would silently lose that video forever. Put it back.
        let requeued = db
            .execute(
                "UPDATE queue SET state = 'pending' WHERE state = 'running'",
                [],
            )
            .unwrap_or(0);
        if requeued > 0 {
            crate::debug_log(&format!("fish requeued running rows={requeued}"));
        }
        let settings = settings::load();
        let initial_config = EngineConfig::from_settings(&settings);
        let state = if initial_config.key.trim().is_empty() {
            FishState::NeedsKey
        } else {
            FishState::Idle
        };
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .context("创建 DeepSeek HTTP 客户端失败")?;
        let engine = Arc::new(FishEngine {
            db: Mutex::new(db),
            path: path.to_path_buf(),
            config: Mutex::new(initial_config),
            state: Mutex::new(state),
            current: Mutex::new(None),
            progress: Mutex::new(None),
            agent: Mutex::new(None),
            agent_images: Mutex::new(HashMap::new()),
            agent_image_seq: AtomicU64::new(1),
            agent_step_seq: AtomicU64::new(1),
            agent_work_dir: Mutex::new(None),
            chat: Mutex::new(None),
            watch: Mutex::new(None),
            watch_cues: Mutex::new(Vec::new()),
            watch_cue_seq: AtomicU64::new(1),
            chat_busy: AtomicBool::new(false),
            active_running: AtomicBool::new(false),
            active_cancel: Arc::new(AtomicBool::new(false)),
            active_note: Mutex::new(String::new()),
            active_current: Mutex::new(None),
            active_mode: Mutex::new("fast".to_string()),
            active_found: AtomicU64::new(0),
            active_skipped: AtomicU64::new(0),
            active_trace: Mutex::new(None),
            active_usage: Mutex::new(ActiveUsage::default()),
            active_report: Mutex::new(None),
            last_progress_publish: Mutex::new(None),
            signals: Mutex::new(None),
            hook: Mutex::new(None),
            step_hook: Mutex::new(None),
            history_revision: AtomicU64::new(0),
            live_sync_ms: AtomicU64::new(0),
            live_chat_id: Mutex::new(String::new()),
            history_hook: Mutex::new(None),
            conclusion_gate: Arc::new(ConclusionGate::default()),
            paused: AtomicBool::new(false),
            stop_requested: AtomicBool::new(false),
            cancel_current: Arc::new(AtomicBool::new(false)),
            generation: AtomicU64::new(0),
            worker_generation: AtomicU64::new(0),
            restart: AtomicBool::new(false),
            worker: AtomicBool::new(false),
            debug_steps: AtomicBool::new(false),
            step_gate: Mutex::new(StepGate::default()),
            step_cv: Condvar::new(),
            persist: AtomicBool::new(true),
            self_ref: Mutex::new(Weak::new()),
            http,
            sidebar_opened: Mutex::new(HashMap::new()),
            sidebar_bundles: Mutex::new(HashMap::new()),
            sidebar_inflight: Mutex::new(Vec::new()),
            sidebar_generations: Mutex::new(HashMap::new()),
            sidebar_generation_seq: AtomicU64::new(1),
            sidebar_enriching: Mutex::new(HashMap::new()),
            sidebar_pending_says: Mutex::new(HashMap::new()),
            sidebar_history_lock: Mutex::new(()),
            sidebar_cancelled: Mutex::new(HashSet::new()),
            sidebar_hidden: Mutex::new(HashSet::new()),
        });
        if let Ok(mut slot) = engine.self_ref.lock() {
            *slot = Arc::downgrade(&engine);
        }
        Ok(engine)
    }

    /// Where this engine stores its data.
    pub fn db_path(&self) -> &Path {
        &self.path
    }

    /// Read one contact sheet back to the renderer. The transcript keeps only
    /// the key; images never ride the snapshot poll.
    pub fn agent_image_data_url(&self, key: &str) -> Result<String> {
        let path = self
            .agent_images
            .lock()
            .map_err(|_| anyhow!("图片索引锁被污染"))?
            .get(key)
            .cloned()
            .ok_or_else(|| anyhow!("图片已过期"))?;
        let bytes = std::fs::read(&path)
            .with_context(|| format!("读取拼图失败：{}", path.display()))?;
        if bytes.len() > 16 * 1024 * 1024 {
            bail!("拼图过大，拒绝发送");
        }
        let mime = if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            "image/png"
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            "image/webp"
        } else {
            "image/jpeg"
        };
        Ok(format!(
            "data:{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        ))
    }

    // -- watch companion ---------------------------------------------------

    /// Bind the standalone Agent to one native player window. Rebinding the
    /// same window/video keeps its cue sheet; a different window starts clean.
    pub fn watch_bind(
        &self,
        player_id: &str,
        bvid: &str,
        title: &str,
        duration_ms: u64,
    ) -> Result<()> {
        let player_id = player_id.trim();
        if player_id.is_empty() {
            bail!("缺少播放窗口编号");
        }
        let bvid = bvid.trim();
        let title = title.trim();
        let mut watch = self
            .watch
            .lock()
            .map_err(|_| anyhow!("一起看状态锁被污染"))?;
        let same = watch
            .as_ref()
            .map(|row| row.player_id == player_id && row.bvid == bvid)
            .unwrap_or(false);
        *watch = Some(WatchBinding {
            player_id: player_id.to_string(),
            bvid: bvid.to_string(),
            title: title.to_string(),
            position_ms: 0,
            duration_ms,
            paused: false,
            updated_at: now(),
        });
        drop(watch);
        if !same {
            if let Ok(mut cues) = self.watch_cues.lock() {
                cues.retain(|cue| cue.player_id != player_id);
            }
        }
        Ok(())
    }

    /// Merge one live playhead reading from the Agent window. Unknown windows
    /// are ignored so a late poll cannot revive a cleared binding.
    pub fn watch_tick(
        &self,
        player_id: &str,
        position_ms: u64,
        duration_ms: u64,
        paused: bool,
    ) {
        let Ok(mut watch) = self.watch.lock() else {
            return;
        };
        let Some(binding) = watch.as_mut() else {
            return;
        };
        if binding.player_id != player_id {
            return;
        }
        binding.position_ms = if duration_ms > 0 {
            position_ms.min(duration_ms)
        } else {
            position_ms
        };
        if duration_ms > 0 {
            binding.duration_ms = duration_ms;
        }
        binding.paused = paused;
        binding.updated_at = now();
    }

    pub fn watch_unbind(&self) {
        if let Ok(mut watch) = self.watch.lock() {
            *watch = None;
        }
        if let Ok(mut cues) = self.watch_cues.lock() {
            cues.clear();
        }
    }

    pub fn watch_state(&self) -> serde_json::Value {
        let binding = self
            .watch
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        let cues = self
            .watch_cues
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        serde_json::json!({ "binding": binding, "cues": cues })
    }

    fn watch_binding(&self) -> Option<WatchBinding> {
        self.watch.lock().ok().and_then(|guard| guard.clone())
    }

    /// Append or replace the Agent's cue sheet for the bound window. This is
    /// called by the `cue_plan` tool, never by a sleeping model thread.
    pub fn watch_plan(
        &self,
        player_id: &str,
        cues: &serde_json::Value,
        mode: &str,
    ) -> Result<Vec<WatchCue>> {
        let binding = self
            .watch_binding()
            .ok_or_else(|| anyhow!("请先在 Agent 的一起看面板连接播放窗口"))?;
        if binding.player_id != player_id.trim() {
            bail!("cue_plan 的 player_id 与当前连接的播放窗口不一致");
        }
        let rows = cues
            .as_array()
            .ok_or_else(|| anyhow!("cue_plan 需要 cues 数组"))?;
        if rows.is_empty() {
            return Ok(self
                .watch_cues
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default());
        }
        if rows.len() > 100 {
            bail!("一次最多写入 100 条打点");
        }
        let replace = mode.eq_ignore_ascii_case("replace");
        let mut store = self
            .watch_cues
            .lock()
            .map_err(|_| anyhow!("打点状态锁被污染"))?;
        if replace {
            store.retain(|cue| cue.player_id != binding.player_id);
        }
        let duration_s = binding.duration_ms as f64 / 1000.0;
        for row in rows {
            let kind = row
                .get("kind")
                .and_then(|value| value.as_str())
                .unwrap_or("comment")
                .trim()
                .to_string();
            if !matches!(kind.as_str(), "comment" | "ask" | "skip_offer" | "highlight") {
                bail!("不支持的打点类型：{kind}");
            }
            let text = row
                .get("text")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();
            if text.is_empty() {
                bail!("打点 {kind} 缺少 text");
            }
            let mut start_s = row
                .get("start_s")
                .and_then(|value| value.as_f64())
                .unwrap_or(0.0)
                .max(0.0);
            let end_s = row
                .get("end_s")
                .and_then(|value| value.as_f64())
                .unwrap_or(0.0)
                .max(0.0);
            let at_s = row
                .get("at_s")
                .and_then(|value| value.as_f64())
                .unwrap_or(start_s);
            if kind == "skip_offer" {
                if start_s <= 0.0 {
                    start_s = at_s;
                }
                if end_s <= start_s {
                    bail!("skip_offer 需要 end_s 大于 start_s");
                }
                if at_s <= 0.0 {
                    start_s = start_s.max(0.0);
                }
            }
            let at_s = if kind == "skip_offer" { start_s.max(0.0) } else { at_s };
            if !at_s.is_finite() || at_s < 0.0 {
                bail!("打点 at_s 无效");
            }
            let at_s = if duration_s > 0.0 {
                at_s.min(duration_s)
            } else {
                at_s
            };
            let end_s = if duration_s > 0.0 {
                end_s.min(duration_s)
            } else {
                end_s
            };
            let confidence = row
                .get("confidence")
                .and_then(|value| value.as_f64())
                .unwrap_or(0.7)
                .clamp(0.0, 1.0);
            let id = format!(
                "cue-{}",
                self.watch_cue_seq.fetch_add(1, Ordering::SeqCst)
            );
            store.push(WatchCue {
                id,
                player_id: binding.player_id.clone(),
                at_s,
                kind,
                text: clip(&text, 500),
                start_s,
                end_s,
                confidence,
                status: "pending".to_string(),
                created_at: now(),
            });
        }
        Ok(store
            .iter()
            .filter(|cue| cue.player_id == binding.player_id)
            .cloned()
            .collect())
    }

    pub fn watch_ack(&self, player_id: &str, cue_id: &str, status: &str) -> Result<()> {
        let status = status.trim();
        if !matches!(status, "fired" | "accepted" | "dismissed" | "expired") {
            bail!("无效的打点状态");
        }
        let mut cues = self
            .watch_cues
            .lock()
            .map_err(|_| anyhow!("打点状态锁被污染"))?;
        let cue = cues
            .iter_mut()
            .find(|cue| cue.id == cue_id && cue.player_id == player_id.trim())
            .ok_or_else(|| anyhow!("找不到这条打点"))?;
        cue.status = status.to_string();
        Ok(())
    }

    pub fn watch_clear(&self, player_id: &str) -> Result<()> {
        let mut cues = self
            .watch_cues
            .lock()
            .map_err(|_| anyhow!("打点状态锁被污染"))?;
        cues.retain(|cue| cue.player_id != player_id.trim());
        Ok(())
    }

    fn clear_agent_images(&self) {
        if let Ok(mut map) = self.agent_images.lock() {
            map.clear();
        }
    }

    fn register_agent_image(
        &self,
        path: PathBuf,
        label: &str,
        width: u32,
        height: u32,
        bytes: u64,
    ) -> AgentImageView {
        let key = format!(
            "img-{}-{}",
            now_ms(),
            self.agent_image_seq.fetch_add(1, Ordering::SeqCst)
        );
        if let Ok(mut map) = self.agent_images.lock() {
            map.insert(key.clone(), path);
        }
        AgentImageView {
            key,
            label: label.to_string(),
            width,
            height,
            bytes,
        }
    }

    /// Optional push-style update for the UI (called after every state change).
    pub fn set_snapshot_hook(&self, hook: Option<SnapshotHook>) {
        if let Ok(mut slot) = self.hook.lock() {
            *slot = hook;
        }
    }

    /// Optional push-style per-step updates. The snapshot's `progress` field
    /// carries the same data for a UI that polls instead.
    pub fn set_step_hook(&self, hook: Option<StepHook>) {
        if let Ok(mut slot) = self.step_hook.lock() {
            *slot = hook;
        }
    }

    /// Optional push-style notification for saved history changes.
    pub fn set_history_hook(&self, hook: Option<HistoryHook>) {
        if let Ok(mut slot) = self.history_hook.lock() {
            *slot = hook;
        }
    }

    pub fn history_revision(&self) -> u64 {
        self.history_revision.load(Ordering::SeqCst)
    }

    fn notify_history(&self, entry_id: &str) {
        let revision = self
            .history_revision
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let hook = self
            .history_hook
            .lock()
            .ok()
            .and_then(|slot| slot.clone());
        if let Some(hook) = hook {
            hook(entry_id, revision);
        }
    }

    /// The instruction that will be hashed into the next prompt.
    pub fn instruction(&self) -> String {
        self.config()
            .map(|config| config.instruction)
            .unwrap_or_else(|_| settings::default_fish_instruction())
    }

    // -- reading -----------------------------------------------------------

    /// Everything the fish panel needs, in one call.
    pub fn snapshot(&self) -> FishSnapshot {
        let state = self
            .state
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or(FishState::Idle);
        let current = self.current.lock().ok().and_then(|guard| guard.clone());
        let progress = self.progress.lock().ok().and_then(|guard| guard.clone());
        let agent = self.agent.lock().ok().and_then(|guard| guard.clone());
        let active_agent = self.active_trace.lock().ok().and_then(|guard| guard.clone());
        let active_usage = self
            .active_usage
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let agent_waiting = self
            .step_gate
            .lock()
            .map(|gate| gate.waiting)
            .unwrap_or(false);
        let mut snapshot = FishSnapshot {
            state,
            current,
            progress,
            agent,
            agent_debug: self.debug_steps.load(Ordering::SeqCst),
            agent_waiting,
            chat_busy: self.chat_busy.load(Ordering::SeqCst),
            worker_alive: self.worker.load(Ordering::SeqCst),
            active_running: self.active_running.load(Ordering::SeqCst),
            active_note: self
                .active_note
                .lock()
                .map(|note| note.clone())
                .unwrap_or_default(),
            active_current: self
                .active_current
                .lock()
                .ok()
                .and_then(|current| current.clone()),
            active_mode: self
                .active_mode
                .lock()
                .map(|mode| mode.clone())
                .unwrap_or_else(|_| "fast".to_string()),
            active_found: self.active_found.load(Ordering::SeqCst) as u32,
            active_skipped: self.active_skipped.load(Ordering::SeqCst) as u32,
            active_agent,
            active_tokens_in: active_usage.tokens_in,
            active_tokens_out: active_usage.tokens_out,
            active_tokens_cached: active_usage.tokens_cached,
            active_cost_cny: active_usage.cost_cny,
            active_report: self
                .active_report
                .lock()
                .ok()
                .and_then(|report| report.clone()),
            montage: montage::status(),
            poster: poster::status(),
            ..FishSnapshot::default()
        };
        let Ok(db) = self.db.lock() else {
            return snapshot;
        };
        snapshot.queued = count(
            &db,
            "SELECT COUNT(*) FROM queue WHERE state IN ('pending','running')",
        )
        .unwrap_or(0) as usize;
        snapshot.done = count(
            &db,
            "SELECT COUNT(DISTINCT bvid) FROM verdicts WHERE error IS NULL",
        )
        .unwrap_or(0) as u32;
        snapshot.errors =
            count(&db, "SELECT COUNT(*) FROM queue WHERE state = 'error'").unwrap_or(0) as u32;
        if let Ok((tokens_in, tokens_out)) = db.query_row(
            "SELECT COALESCE(SUM(tokens_in), 0), COALESCE(SUM(tokens_out), 0) FROM verdicts",
            [],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
        ) {
            snapshot.tokens_in = tokens_in.max(0) as u64;
            snapshot.tokens_out = tokens_out.max(0) as u64;
        }
        snapshot.last = last_verdict(&db).ok().flatten();
        snapshot
    }

    /// Newest verdicts first (failed attempts are not shown).
    pub fn verdicts(&self, limit: usize) -> Result<Vec<VerdictView>> {
        let db = self.lock_db()?;
        let mut statement = db.prepare(VERDICT_SELECT)?;
        let rows = statement.query_map(params![limit as i64], verdict_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Queue rows in `error`, newest first. The overview shows `last_error`
    /// verbatim; this is the "why did nothing happen?" answer.
    pub fn errors(&self, limit: usize) -> Result<Vec<QueueError>> {
        let db = self.lock_db()?;
        let mut statement = db.prepare(
            "SELECT q.bvid, COALESCE(v.title, ''), q.attempts, \
             COALESCE(q.last_error, ''), q.updated_at FROM queue q \
             LEFT JOIN videos v ON v.bvid = q.bvid \
             WHERE q.state = 'error' ORDER BY q.updated_at DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit.max(1) as i64], |row| {
            Ok(QueueError {
                bvid: row.get(0)?,
                title: row.get(1)?,
                attempts: row.get(2)?,
                last_error: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Whether this video is already in the watched ledger. The feed picker
    /// skips these; the test bench can also check one directly.
    pub fn is_watched(&self, bvid: &str) -> Result<bool> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return Ok(false);
        }
        let db = self.lock_db()?;
        let row: Option<String> = db
            .query_row(
                "SELECT bvid FROM watched WHERE bvid = ?1",
                params![bvid],
                |row| row.get(0),
            )
            .optional()?;
        Ok(row.is_some())
    }

    /// True while the row is anywhere in the queue (pending / running / error).
    /// Auto-fill uses this together with [`FishEngine::is_watched`] so it never
    /// feeds a video that is already in the database queue; retrying an error
    /// stays an explicit action.
    pub fn is_queued(&self, bvid: &str) -> Result<bool> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return Ok(false);
        }
        let db = self.lock_db()?;
        let row: Option<String> = db
            .query_row(
                "SELECT bvid FROM queue WHERE bvid = ?1",
                params![bvid],
                |row| row.get(0),
            )
            .optional()?;
        Ok(row.is_some())
    }

    /// Record a video as watched. `source` is `fish` for a completed watch run
    /// and `manual` for the test bench.
    pub fn mark_watched(&self, bvid: &str, source: &str) -> Result<()> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少 bvid");
        }
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO watched (bvid, at, source) VALUES (?1, ?2, ?3) \
             ON CONFLICT(bvid) DO UPDATE SET at = excluded.at, source = excluded.source",
            params![bvid, now(), source.trim()],
        )?;
        Ok(())
    }

    /// Move every `error` row back to `pending` (attempts are kept, so a
    /// permanently broken video cannot masquerade as a fresh one).
    pub fn retry_errors(&self) -> Result<usize> {
        let at = now();
        let changed = {
            let db = self.lock_db()?;
            db.execute(
                "UPDATE queue SET state = 'pending', last_error = NULL, updated_at = ?1 \
                 WHERE state = 'error'",
                params![at],
            )?
        };
        crate::debug_log(&format!("fish retry errors rows={changed}"));
        self.publish();
        Ok(changed)
    }

    /// Aggregates for the last `days` days; `0` means "since the beginning".
    ///
    /// The native UI can use [`FishEngine::dashboard`] for the 今日/7 天/30 天
    /// header; this is the flat window form used by tests and one-off reports.
    #[allow(dead_code)] // see `FishStats`
    pub fn stats(&self, days: u32) -> Result<FishStats> {
        let since = if days == 0 {
            0
        } else {
            now() - days as i64 * 86_400
        };
        let tally = {
            let db = self.lock_db()?;
            aggregate_since(&db, since)?
        };
        Ok(FishStats {
            watched: tally.counts.watched,
            recommend: tally.counts.recommend,
            tokens_in: tally.counts.tokens_in,
            tokens_out: tally.counts.tokens_out,
            top_tags: tally.top_tags,
            score_histogram: tally.score_histogram,
        })
    }

    /// The header's numbers: today / 7 days / 30 days, on **local calendar**
    /// day boundaries so they agree with the history's day sections.
    pub fn dashboard(&self) -> Result<FishDashboard> {
        let offset = local_offset();
        let today = day_key(now(), offset);
        // `day_start` is the Unix second of local midnight.
        let today_start = today * 86_400 - offset;
        let db = self.lock_db()?;
        let today_tally = aggregate_since(&db, today_start)?;
        let week_tally = aggregate_since(&db, today_start - 6 * 86_400)?;
        let month_tally = aggregate_since(&db, today_start - 29 * 86_400)?;
        Ok(FishDashboard {
            today: today_tally.counts,
            week: week_tally.counts,
            month: month_tally.counts,
            top_tags: month_tally.top_tags,
            score_histogram: month_tally.score_histogram,
        })
    }

    /// When the owner last cleared the 推荐流, or `0` for "never".
    ///
    /// The marker lives in `kv` (not in the verdicts table): 清空 drops the
    /// queue and hides the cards judged before the click, while every verdict
    /// row stays readable in 历史.
    pub fn cleared_at(&self) -> i64 {
        let Ok(db) = self.lock_db() else {
            return 0;
        };
        db.query_row("SELECT v FROM kv WHERE k = 'cleared_at'", [], |row| {
            row.get::<_, String>(0)
        })
        .optional()
        .ok()
        .flatten()
        .and_then(|text| text.trim().parse::<i64>().ok())
        .unwrap_or(0)
    }

    /// 清空推荐流: drop every queue row and pin the cleared marker to *now*.
    ///
    /// Verdicts are history and are never deleted — the report says how many
    /// were kept, and the UI keeps rendering them under 历史.
    pub fn clear_queue(&self) -> Result<ClearReport> {
        let at = now();
        let (cleared, kept) = {
            let mut db = self.lock_db()?;
            let tx = db.transaction()?;
            let cleared = tx.execute(
                "DELETE FROM queue WHERE state IN ('pending','running','error')",
                [],
            )?;
            tx.execute(
                "INSERT INTO kv (k, v) VALUES ('cleared_at', ?1) \
                 ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                params![at.to_string()],
            )?;
            let kept: i64 = tx.query_row("SELECT COUNT(*) FROM verdicts", [], |row| row.get(0))?;
            tx.commit()?;
            (cleared, kept.max(0) as usize)
        };
        crate::debug_log(&format!("fish clear queue={cleared} verdicts_kept={kept}"));
        self.set_current(None);
        self.clear_progress();
        // After the transaction released the connection: `publish` takes the
        // same lock for its snapshot.
        self.publish();
        Ok(ClearReport {
            cleared,
            verdicts_kept: kept,
        })
    }

    // -- writing -----------------------------------------------------------

    /// Queue feed cards for the next run.
    ///
    /// Dedupe rules, in order: an empty `bvid` is dropped; a video judged
    /// successfully within [`DEDUPE_WINDOW_S`] is skipped entirely; a row that
    /// is already `pending`/`running` keeps its state (only its priority may
    /// rise), so a second `enqueue` never duplicates work in flight.
    pub fn enqueue(&self, items: &[FeedItem]) {
        self.enqueue_with(items, false);
    }

    /// Re-watch now: the same queue path without the seven-day dedupe. Used by
    /// an explicit "再看一次" / QA run; the store keeps the previous verdict as
    /// history and the feed shows the newest row.
    pub fn enqueue_now(&self, items: &[FeedItem]) {
        self.enqueue_with(items, true);
    }

    fn enqueue_with(&self, items: &[FeedItem], force: bool) {
        if items.is_empty() {
            return;
        }
        if let Err(err) = self.enqueue_inner(items, force) {
            crate::debug_log(&format!("fish enqueue failed: {err:#}"));
        }
        self.publish();
    }

    /// Feed exactly one video (the auto-filler path). Returns false when the
    /// seven-day dedupe skipped it, so the page can try another candidate.
    pub fn enqueue_one(&self, item: &FeedItem) -> Result<bool> {
        let accepted = self.enqueue_inner(std::slice::from_ref(item), false)?;
        if accepted > 0 {
            self.publish();
        }
        Ok(accepted > 0)
    }

    fn enqueue_inner(&self, items: &[FeedItem], force: bool) -> Result<usize> {
        let at = now();
        let mut db = self.lock_db()?;
        let tx = db.transaction()?;
        let total = items.len() as i64;
        let mut accepted = 0usize;
        for (index, item) in items.iter().enumerate() {
            let bvid = item.bvid.trim();
            if bvid.is_empty() {
                continue;
            }
            let recent: Option<i64> = if force {
                None
            } else {
                tx.query_row(
                    "SELECT at FROM verdicts WHERE bvid = ?1 AND error IS NULL \
                     ORDER BY at DESC LIMIT 1",
                    params![bvid],
                    |row| row.get(0),
                )
                .optional()?
            };
            if let Some(at) = recent {
                if at >= now() - DEDUPE_WINDOW_S {
                    continue;
                }
            }
            tx.execute(
                "INSERT INTO videos (bvid, cid, title, up_mid, up_name, duration_s, view_count, \
                 pub_ts, cover, tname, first_seen, last_seen) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, '', ?10, ?10) \
                 ON CONFLICT(bvid) DO UPDATE SET cid = excluded.cid, title = excluded.title, \
                 up_mid = excluded.up_mid, up_name = excluded.up_name, \
                 duration_s = excluded.duration_s, view_count = excluded.view_count, \
                 pub_ts = excluded.pub_ts, cover = excluded.cover, last_seen = excluded.last_seen",
                params![
                    bvid,
                    item.cid as i64,
                    item.title,
                    item.owner_mid,
                    item.owner,
                    item.duration as i64,
                    item.view as i64,
                    item.pub_ts,
                    item.pic,
                    at
                ],
            )?;
            // Earlier feed cards get higher priority: the fish walks the feed in
            // the order the user would have scrolled it.
            let priority = total - index as i64;
            let changed = tx.execute(
                "INSERT INTO queue (bvid, state, priority, attempts, last_error, updated_at) \
                 VALUES (?1, 'pending', ?2, 0, NULL, ?3) \
                 ON CONFLICT(bvid) DO UPDATE SET \
                 priority = MAX(queue.priority, excluded.priority), \
                 state = CASE queue.state WHEN 'running' THEN 'running' ELSE 'pending' END, \
                 updated_at = excluded.updated_at",
                params![bvid, priority, at],
            )?;
            if changed > 0 {
                accepted += 1;
            }
        }
        tx.commit()?;
        Ok(accepted)
    }

    /// Replace the 鱼主人的指令 and persist it (settings, when this engine owns
    /// the user's file).
    pub fn set_instruction(&self, text: &str) {
        let value = settings::normalise_fish_instruction(text);
        if let Ok(mut config) = self.config.lock() {
            config.instruction = value.clone();
        }
        if self.persist.load(Ordering::SeqCst) {
            let mut stored = settings::load();
            stored.fish_instruction = value;
            if let Err(err) = settings::save(&stored) {
                crate::debug_log(&format!("fish instruction save failed: {err:#}"));
            }
        }
        self.publish();
    }

    /// Re-read `settings.json` (key, model, instruction, budget, interval).
    pub fn refresh_from_settings(&self) {
        let stored = settings::load();
        let next = EngineConfig::from_settings(&stored);
        let ready = !next.key.trim().is_empty();
        if let Ok(mut config) = self.config.lock() {
            *config = next;
        }
        let needs_key = self
            .state
            .lock()
            .ok()
            .map(|state| matches!(*state, FishState::NeedsKey))
            .unwrap_or(false);
        let idle = self
            .state
            .lock()
            .ok()
            .map(|state| matches!(*state, FishState::Idle))
            .unwrap_or(false);
        if needs_key && ready {
            self.set_state(FishState::Idle);
        } else if idle && !ready {
            self.set_state(FishState::NeedsKey);
        }
    }

    // -- control -----------------------------------------------------------

    /// Turn single-step debugging on/off. Turning it off releases a parked
    /// worker and lets it continue; turning it on takes effect at the next
    /// model turn boundary.
    pub fn set_agent_debug(&self, enabled: bool) {
        let was = self.debug_steps.swap(enabled, Ordering::SeqCst);
        let was_waiting = self
            .step_gate
            .lock()
            .map(|mut gate| {
                if enabled {
                    gate.permit = false;
                    gate.waiting
                } else {
                    let waiting = gate.waiting;
                    gate.permit = true;
                    gate.waiting = false;
                    waiting
                }
            })
            .unwrap_or(false);
        if !enabled {
            if was_waiting && self.worker_alive() && self.paused.load(Ordering::SeqCst) {
                self.paused.store(false, Ordering::SeqCst);
                self.set_state(FishState::Running);
            }
            self.step_cv.notify_all();
        }
        crate::debug_log(&format!(
            "fish agent debug={} was={was}",
            u8::from(enabled)
        ));
        self.publish();
    }

    /// Release exactly one model turn. The worker consumes the permit at its
    /// next gate, runs one turn (DeepSeek request + any tool calls), then parks
    /// again if debug mode is still on.
    pub fn approve_agent_step(&self) -> bool {
        if !self.debug_steps.load(Ordering::SeqCst) || self.paused.load(Ordering::SeqCst) {
            return false;
        }
        let Ok(mut gate) = self.step_gate.lock() else {
            return false;
        };
        gate.permit = true;
        gate.waiting = false;
        drop(gate);
        self.step_cv.notify_all();
        self.publish();
        true
    }

    fn clear_step_waiting(&self) {
        if let Ok(mut gate) = self.step_gate.lock() {
            gate.waiting = false;
            gate.permit = false;
        }
        self.step_cv.notify_all();
    }

    /// Park the worker before one model turn when debug mode is on. Returns
    /// false when the worker was stopped/paused while waiting.
    fn wait_for_agent_step(&self, generation: u64) -> bool {
        if !self.debug_steps.load(Ordering::SeqCst) {
            return true;
        }
        let Ok(mut gate) = self.step_gate.lock() else {
            return false;
        };
        if gate.permit {
            gate.permit = false;
            gate.waiting = false;
            drop(gate);
            return true;
        }
        gate.waiting = true;
        drop(gate);
        self.agent_with(|agent| agent.set_note("单步调试 · 等待下一步"));
        self.progress_note("单步调试 · 等待下一步");
        self.publish();
        let Ok(mut gate) = self.step_gate.lock() else {
            return false;
        };
        loop {
            if self.stop_requested.load(Ordering::SeqCst)
                || self.cancel_current.load(Ordering::SeqCst)
                || generation != self.generation.load(Ordering::SeqCst)
            {
                gate.waiting = false;
                drop(gate);
                self.publish();
                return false;
            }
            if gate.permit {
                gate.permit = false;
                gate.waiting = false;
                drop(gate);
                self.publish();
                return true;
            }
            match self
                .step_cv
                .wait_timeout(gate, Duration::from_millis(100))
            {
                Ok((next, _)) => gate = next,
                Err(poisoned) => {
                    let (next, _) = poisoned.into_inner();
                    gate = next;
                }
            }
        }
    }

    /// Start (or resume) the worker with a logged-in Bilibili session.
    ///
    /// Every call bumps the worker generation. A worker from an older
    /// generation stops at its next safe point and never writes a verdict; if it
    /// is still winding down, [`FishEngine::spawn_worker`] hands the new
    /// generation to a fresh thread. This is what makes `stop` → `start` safe.
    pub fn start(&self, session: Arc<Session>) {
        self.refresh_from_settings();
        // A debug run parked at the approval gate keeps its whole session
        // (messages, chosen video, clips).  Start resumes that exact run with
        // one turn instead of spawning a fresh worker and losing the context.
        let parked = self.worker_alive()
            && self.debug_steps.load(Ordering::SeqCst)
            && self.paused.load(Ordering::SeqCst)
            && self
                .step_gate
                .lock()
                .map(|gate| gate.waiting)
                .unwrap_or(false);
        if parked {
            if let Ok(mut slot) = self.signals.lock() {
                *slot = Some(Signals::Live(session));
            }
            self.cancel_current.store(false, Ordering::SeqCst);
            self.paused.store(false, Ordering::SeqCst);
            self.set_state(FishState::Running);
            self.approve_agent_step();
            return;
        }
        // A redundant 开始 while the worker is already running only replaces
        // the session: bumping the generation here would abort the video in
        // flight. Paused/stopped workers take the generation-safe path below.
        let running = self.worker_alive()
            && !self.paused.load(Ordering::SeqCst)
            && !self.stop_requested.load(Ordering::SeqCst);
        if running {
            if let Ok(mut slot) = self.signals.lock() {
                *slot = Some(Signals::Live(session));
            }
            self.cancel_current.store(false, Ordering::SeqCst);
            self.paused.store(false, Ordering::SeqCst);
            return;
        }
        // In single-step mode the first click of 开始 should run one turn, not
        // sit at the gate before the user can see anything. `spawn_with` clears
        // the paused flag below; do it before priming so approve_agent_step
        // does not reject the permit.
        self.paused.store(false, Ordering::SeqCst);
        if self.debug_steps.load(Ordering::SeqCst) {
            self.approve_agent_step();
        }
        self.spawn_with(Signals::Live(session));
    }

    /// Ask the worker to finish the current video and take no new one. The
    /// verdict for that video is never lost.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        self.set_state(FishState::Paused);
    }

    /// Pause **now**: the current watch run is cancelled at the next step /
    /// vision batch / DeepSeek poll, its queue row goes back to
    /// `pending`, and the worker waits for `start`. Safe when no worker exists.
    pub fn pause_now(&self) {
        self.cancel_current.store(true, Ordering::SeqCst);
        self.paused.store(true, Ordering::SeqCst);
        self.clear_step_waiting();
        self.finish_progress("cancelled", "已暂停；正在取消当前步骤");
        self.set_state(FishState::Paused);
        self.publish();
    }

    /// Stop the worker and invalidate its generation. The current run is
    /// cancelled like `pause_now` and its row returns to the queue; the thread
    /// exits instead of waiting. Call this when leaving the fish page or the
    /// application. Idempotent.
    pub fn stop(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.stop_requested.store(true, Ordering::SeqCst);
        self.paused.store(true, Ordering::SeqCst);
        self.cancel_current.store(true, Ordering::SeqCst);
        self.restart.store(false, Ordering::SeqCst);
        self.clear_step_waiting();
        self.set_current(None);
        self.finish_progress("cancelled", "已停止；当前视频已放回队列");
        self.set_state(FishState::Idle);
        crate::debug_log("fish stop requested");
    }

    /// Alias used by the UI's Drop/exit path: there is no separate shutdown
    /// hook in `core`.
    pub fn shutdown(&self) {
        self.stop();
    }

    /// Send one user message to the conversational Agent. A second message
    /// while the previous answer is still running is rejected; the UI disables
    /// the composer until the snapshot says the turn has finished.
    pub fn chat(&self, session: Arc<Session>, text: String) -> Result<()> {
        let text = text.trim().to_string();
        if text.is_empty() {
            bail!("消息不能为空");
        }
        if self.chat_busy.swap(true, Ordering::SeqCst) {
            bail!("Agent 正在回复，等它说完");
        }
        let config = match self.config() {
            Ok(config) => config,
            Err(error) => {
                self.chat_busy.store(false, Ordering::SeqCst);
                return Err(error);
            }
        };
        if config.key.trim().is_empty() {
            self.chat_busy.store(false, Ordering::SeqCst);
            bail!("还没有配置模型服务，请在 设置 → 模型接入 里配置");
        }
        let mut guard = match self.chat.lock() {
            Ok(guard) => guard,
            Err(_) => {
                self.chat_busy.store(false, Ordering::SeqCst);
                bail!("Agent 会话状态不可用");
            }
        };
        if guard.is_none() {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            let work_dir = std::env::temp_dir()
                .join("biibiagent-fish-chat")
                .join(format!("chat-{stamp}"));
            if let Err(error) = std::fs::create_dir_all(&work_dir) {
                self.chat_busy.store(false, Ordering::SeqCst);
                bail!("创建 Agent 工作目录失败：{error}");
            }
            let system = agent_tools::CHAT_SYSTEM_PROMPT.to_string();
            self.clear_agent_images();
            if let Ok(mut slot) = self.agent.lock() {
                let mut view = AgentView::begin_chat(&config.model);
                view.system_prompt = system.clone();
                *slot = Some(view);
            }
            if let Ok(mut slot) = self.agent_work_dir.lock() {
                *slot = Some(work_dir.clone());
            }
            let session = opencode_session("chat");
            *guard = Some(ChatSession {
                id: session.clone(),
                title: String::new(),
                messages: vec![serde_json::json!({ "role": "system", "content": system })],
                tools: AgentRunState {
                    opened: None,
                    movie: None,
                    movie_bvid: String::new(),
                    work_dir: work_dir.clone(),
                    clip_count: 0,
                    clips: Vec::new(),
                    network_bytes: 0,
                    system_prompt: system.clone(),
                    user_prompt: String::new(),
                    total_in: 0,
                    total_out: 0,
                    rate: None,
                    no_candidates: false,
                    chat: true,
                },
                work_dir,
                session,
                tokens_cached: 0,
                cost_cny: 0.0,
                model_ms: 0,
            });
        }
        if guard
            .as_ref()
            .map(|chat| chat.id.starts_with("sidebar-"))
            .unwrap_or(false)
        {
            self.chat_busy.store(false, Ordering::SeqCst);
            bail!("当前是 AI 陪看对话，请在对话里直接输入补充内容");
        }
        let Some(mut chat) = guard.take() else {
            self.chat_busy.store(false, Ordering::SeqCst);
            bail!("Agent 会话状态不可用");
        };
        drop(guard);
        if let Ok(mut slot) = self.live_chat_id.lock() {
            *slot = chat.id.clone();
        }

        chat.messages.push(serde_json::json!({
            "role": "user",
            "content": text,
        }));
        self.agent_push(AgentStepView {
            id: self.agent_next_id("msg"),
            kind: "user".to_string(),
            title: "你".to_string(),
            state: "ok".to_string(),
            detail: clip(&collapse_ws(&text), 180),
            thinking: text.clone(),
            tool: "user".to_string(),
            ..AgentStepView::default()
        });
        self.agent_with(|agent| {
            agent.state = "running".to_string();
            agent.note = "正在回复…".to_string();
        });
        if chat.title.trim().is_empty() {
            chat.title = chat_title(&text);
        }
        if let Err(error) = self.persist_chat(&chat) {
            crate::debug_log(&format!("agent chat persist failed: {error:#}"));
        }
        self.set_state(FishState::Running);
        self.publish();

        let Some(engine) = self.self_ref.lock().ok().and_then(|slot| slot.upgrade()) else {
            self.chat_busy.store(false, Ordering::SeqCst);
            bail!("引擎未初始化");
        };
        let spawned = std::thread::Builder::new()
            .name("fish-chat".into())
            .spawn(move || {
                let generation = engine.generation.load(Ordering::SeqCst);
                let (chat, result) = engine.run_chat_turn(&config, generation, chat, session);
                if let Ok(mut slot) = engine.chat.lock() {
                    *slot = Some(chat);
                }
                if let Err(error) = engine.persist_current_chat() {
                    crate::debug_log(&format!("agent chat persist failed: {error:#}"));
                }
                engine.cancel_current.store(false, Ordering::SeqCst);
                match result {
                    Ok(()) => {
                        engine.agent_with(|agent| {
                            agent.state = "idle".to_string();
                            agent.note = "等你说话。".to_string();
                        });
                        engine.set_state(FishState::Idle);
                    }
                    Err(error) => {
                        let message = format!("{error:#}");
                        if message.contains("已取消") {
                            engine.agent_with(|agent| {
                                agent.state = "idle".to_string();
                                agent.note = "已停止。".to_string();
                            });
                            engine.set_state(FishState::Idle);
                        } else {
                            engine.agent_push(AgentStepView {
                                id: engine.agent_next_id("error"),
                                kind: "error".to_string(),
                                title: "运行出错".to_string(),
                                state: "failed".to_string(),
                                detail: clip(&message, 240),
                                thinking: message.clone(),
                                tool: "deepseek".to_string(),
                                ..AgentStepView::default()
                            });
                            engine.agent_with(|agent| {
                                agent.state = "error".to_string();
                                agent.note = message.clone();
                            });
                            engine.set_state(FishState::Error(message));
                        }
                    }
                }
                engine.chat_busy.store(false, Ordering::SeqCst);
                // Flush the final idle/error transcript state to SQLite even if
                // the streaming throttle would otherwise skip this last frame.
                engine.live_sync_ms.store(0, Ordering::Relaxed);
                engine.persist_live_agent();
                engine.publish();
            });
        if spawned.is_err() {
            self.chat_busy.store(false, Ordering::SeqCst);
            self.set_state(FishState::Error("无法启动 Agent 线程".to_string()));
            bail!("无法启动 Agent 线程");
        }
        Ok(())
    }

    /// Stop the current chat turn. The thread keeps the conversation; the next
    /// message can continue from the same context.
    pub fn cancel_chat(&self) {
        if let Some(current_id) = self.sidebar_current_chat_id() {
            if current_id.starts_with("sidebar-") {
                if let Some(bvid) = self.sidebar_bvid_from_entry_id(&current_id) {
                    if self.sidebar_cancel_active(&bvid) {
                        self.publish();
                        return;
                    }
                }
            }
        }
        self.cancel_current.store(true, Ordering::SeqCst);
        self.agent_with(|agent| {
            agent.note = "正在停止…".to_string();
        });
        self.publish();
    }

    /// Conversations persisted for the standalone Agent window, newest first.
    /// Stream normalized transcript deltas from SQLite for the chat frontend.
    /// `since` is the last revision the frontend applied; zero asks for all rows.
    pub fn chat_poll(&self, id: &str, since: u64) -> Result<serde_json::Value> {
        let chat_id = id.trim();
        if chat_id.is_empty() {
            bail!("缺少对话 id");
        }
        let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
        let row: Option<(i64, String)> = db
            .query_row(
                "SELECT rev, meta FROM chat_sync WHERE chat_id=?1",
                params![chat_id],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?;
        let Some((rev, meta_raw)) = row else {
            return Ok(serde_json::json!({
                "chat_id": chat_id,
                "revision": 0,
                "reset": since == 0,
                "order": [],
                "upserts": [],
                "deleted": [],
                "meta": {},
                "missing": true
            }));
        };
        let mut stmt = db.prepare(
            "SELECT step_id FROM chat_messages WHERE chat_id=?1 ORDER BY ord ASC, step_id ASC",
        )?;
        let order = stmt
            .query_map(params![chat_id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut stmt = db.prepare(
            "SELECT payload FROM chat_messages WHERE chat_id=?1 AND rev>?2 ORDER BY ord ASC, step_id ASC",
        )?;
        let upserts = stmt
            .query_map(params![chat_id, since as i64], |row| row.get::<_, String>(0))?
            .filter_map(|item| item.ok())
            .filter_map(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
            .collect::<Vec<_>>();
        let mut stmt = db.prepare(
            "SELECT step_id FROM chat_message_deletes WHERE chat_id=?1 AND rev>?2 ORDER BY rev ASC",
        )?;
        let raw_deleted = stmt
            .query_map(params![chat_id, since as i64], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut seen = std::collections::HashSet::new();
        let deleted = raw_deleted
            .into_iter()
            .filter(|item| seen.insert(item.clone()))
            .collect::<Vec<_>>();
        let meta: serde_json::Value =
            serde_json::from_str(&meta_raw).unwrap_or_else(|_| serde_json::json!({}));
        Ok(serde_json::json!({
            "chat_id": chat_id,
            "revision": rev,
            "reset": since == 0,
            "order": order,
            "upserts": upserts,
            "deleted": deleted,
            "meta": meta
        }))
    }

    pub fn chat_list(&self) -> Result<serde_json::Value> {
        self.chat_list_page(0, 100)
    }

    /// One lazily loaded page of saved conversations. The history list asks
    /// for 20 rows at a time (and prefetches before the last loaded row)
    /// instead of materialising the whole table, while `total` and `totals`
    /// still describe every saved conversation for the summary line.
    pub fn chat_list_page(&self, offset: usize, limit: usize) -> Result<serde_json::Value> {
        let offset = offset as i64;
        let limit = limit.clamp(1, 200) as i64;
        let live_id = self
            .live_chat_id
            .lock()
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        let current = self
            .chat
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|chat| chat.id.clone()))
            .or(live_id);
        let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
        let mut statement = db.prepare(
            "SELECT id, title, created_at, updated_at, message_count, \
             tokens_in, tokens_out, tokens_cached, cost_cny, model_ms \
             FROM chats ORDER BY updated_at DESC, id DESC LIMIT ?1 OFFSET ?2",
        )?;
        let items = statement
            .query_map(params![limit, offset], |row| {
                Ok(ChatMeta {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    created_at: row.get(2)?,
                    updated_at: row.get(3)?,
                    message_count: row.get(4)?,
                    tokens_in: row.get::<_, i64>(5)?.max(0) as u64,
                    tokens_out: row.get::<_, i64>(6)?.max(0) as u64,
                    tokens_cached: row.get::<_, i64>(7)?.max(0) as u64,
                    cost_cny: row.get(8)?,
                    model_ms: row.get::<_, i64>(9)?.max(0) as u64,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let (total, tokens_in, tokens_out, tokens_cached, cost_cny, model_ms): (
            i64,
            i64,
            i64,
            i64,
            f64,
            i64,
        ) = db.query_row(
            "SELECT COUNT(*), COALESCE(SUM(tokens_in), 0), COALESCE(SUM(tokens_out), 0), \
             COALESCE(SUM(tokens_cached), 0), COALESCE(SUM(cost_cny), 0), \
             COALESCE(SUM(model_ms), 0) FROM chats",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )?;
        let total = total.max(0) as usize;
        let loaded = items.len();
        Ok(serde_json::json!({
            "current": current,
            "items": items,
            "revision": self.history_revision(),
            "offset": offset.max(0) as usize,
            "limit": limit as usize,
            "total": total,
            "has_more": (offset.max(0) as usize).saturating_add(loaded) < total,
            "totals": {
                "chats": total,
                "tokens_in": tokens_in.max(0),
                "tokens_out": tokens_out.max(0),
                "tokens_cached": tokens_cached.max(0),
                "cost_cny": cost_cny.max(0.0),
                "model_ms": model_ms.max(0),
            }
        }))
    }

    /// Restore one persisted conversation into the live chat slot.
    pub fn select_chat(&self, id: &str) -> Result<()> {
        if self.chat_busy.load(Ordering::SeqCst) {
            bail!("Agent 正在回复，等它说完");
        }
        let id = id.trim();
        if id.is_empty() {
            bail!("需要对话 id");
        }
        self.persist_current_chat()?;
        let data: Option<String> = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .optional()?
        };
        let Some(data) = data else {
            bail!("对话不存在");
        };
        let mut saved: SavedChat = serde_json::from_str(&data).context("读取对话失败")?;
        // Older sidebar history entries only carried the overview step; fill
        // in the evidence/tool rows and recover the first quick-draft round
        // from the cached bundle / raw quick response when possible.
        if saved.id.starts_with("sidebar-") {
            if sidebar_normalize_saved_history(&mut saved) {
                let _ = self.persist_sidebar_chat(&saved);
            }
            let has_process = saved
                .agent
                .steps
                .iter()
                .any(|step| is_sidebar_process_step(&step.id));
            let has_draft = saved
                .agent
                .steps
                .iter()
                .any(|step| step.id == "side-draft");
            let has_overview = saved
                .agent
                .steps
                .iter()
                .any(|step| step.id == "side-overview");
            let can_recover_draft =
                !has_draft && has_overview && sidebar_legacy_draft_text(&saved.agent.steps).is_some();
            let has_quick_prompt = saved
                .agent
                .steps
                .iter()
                .any(|step| step.id == "side-prompt-quick");
            let has_enrich_prompt = saved
                .agent
                .steps
                .iter()
                .any(|step| step.id == "side-prompt-enrich");
            let has_enrich_process = saved
                .agent
                .steps
                .iter()
                .any(|step| step.id.starts_with("side-enrich-"));
            let needs_prompt_backfill = !has_quick_prompt
                || (has_enrich_process && !has_enrich_prompt);
            if has_overview && (!has_process || can_recover_draft || needs_prompt_backfill) {
                let bvid = saved.agent.bvid.trim().to_string();
                let bvid = if bvid.is_empty() {
                    saved.id.trim_start_matches("sidebar-").to_string()
                } else {
                    bvid
                };
                let bundle = self
                    .sidebar_bundle_get(&bvid)
                    .or_else(|| sidebar_bundle_from_saved(&saved, &bvid));
                if let Some(bundle) = bundle {
                    let fallback = saved.agent.model.clone();
                    let model = bundle
                        .get("model")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&fallback);
                    if let Some(updated) = apply_sidebar_overview(
                        Some(saved.clone()),
                        &bundle,
                        model,
                        None,
                        None,
                        0,
                        now_ms(),
                    ) {
                        if self.persist_sidebar_chat(&updated).is_ok() {
                            saved = updated;
                        }
                    }
                }
            }
        }
        let sidebar_active_bvid = if saved.id.starts_with("sidebar-") {
            self.sidebar_bvid_from_entry_id(&saved.id)
                .filter(|bvid| self.sidebar_loop_active(bvid))
        } else {
            None
        };
        let sync_id = saved.id.clone();
        let sync_agent = saved.agent.clone();
        if let Ok(mut slot) = self.live_chat_id.lock() {
            *slot = sync_id.clone();
        }
        self.install_saved_chat(saved)?;
        if let Ok(mut db) = self.db.lock() {
            let _ = sync_chat_messages_db(&mut db, &sync_id, &sync_agent, now());
        }
        if sidebar_active_bvid.is_some() {
            if let Ok(mut slot) = self.agent.lock() {
                if let Some(agent) = slot.as_mut() {
                    agent.state = "running".to_string();
                    agent.note = "AI 陪看 · 正在生成…".to_string();
                }
            }
            self.publish();
        }
        Ok(())
    }

    /// Make a persisted conversation the live chat slot. Shared by history
    /// selection and in-place updates when the sidebar adds a turn to the
    /// conversation that is currently open in the Agent panel.
    fn install_saved_chat(&self, saved: SavedChat) -> Result<()> {
        let work_dir = PathBuf::from(&saved.work_dir);
        std::fs::create_dir_all(&work_dir)
            .with_context(|| format!("创建对话工作目录失败：{}", work_dir.display()))?;
        let tokens_in = saved.tokens_in.max(saved.agent.tokens_in);
        let tokens_out = saved.tokens_out.max(saved.agent.tokens_out);
        let tokens_cached = saved.tokens_cached.max(saved.agent.tokens_cached);
        let cost_cny = if saved.cost_cny > 0.0 {
            saved.cost_cny
        } else {
            saved.agent.cost_cny
        };
        let model_ms = if saved.model_ms > 0 {
            saved.model_ms
        } else {
            saved.agent.steps.iter().map(|step| step.ms).sum()
        };
        let mut agent = saved.agent;
        let sidebar_chat = saved.id.starts_with("sidebar-");
        agent.model_ms = model_ms;
        agent.state = "idle".to_string();
        agent.note = "等你说话。".to_string();
        let current = saved
            .opened
            .as_ref()
            .map(|opened| (opened.bvid.clone(), opened.title.clone()));
        let system = if sidebar_chat {
            String::new()
        } else if agent.system_prompt.trim().is_empty() {
            agent_tools::CHAT_SYSTEM_PROMPT.to_string()
        } else {
            agent.system_prompt.clone()
        };
        let chat = ChatSession {
            id: saved.id,
            title: saved.title,
            messages: saved.messages,
            tools: AgentRunState {
                opened: saved.opened,
                movie: None,
                movie_bvid: String::new(),
                work_dir: work_dir.clone(),
                clip_count: 0,
                clips: Vec::new(),
                network_bytes: 0,
                system_prompt: system,
                user_prompt: String::new(),
                total_in: tokens_in,
                total_out: tokens_out,
                rate: None,
                no_candidates: false,
                chat: true,
            },
            work_dir: work_dir.clone(),
            session: saved.session,
            tokens_cached,
            cost_cny,
            model_ms,
        };
        if let Ok(mut slot) = self.chat.lock() {
            *slot = Some(chat);
        }
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(agent);
        }
        if let Ok(mut slot) = self.agent_work_dir.lock() {
            *slot = Some(work_dir);
        }
        self.clear_agent_images();
        if let Ok(mut map) = self.agent_images.lock() {
            for (key, path) in saved.images {
                map.insert(key, PathBuf::from(path));
            }
        }
        self.set_current(current);
        self.set_state(FishState::Idle);
        self.publish();
        Ok(())
    }

    /// Delete one persisted conversation and its working directory. Deleting
    /// the current conversation loads the newest remaining one, or starts a
    /// fresh empty chat when this was the last one.
    pub fn delete_chat(&self, id: &str) -> Result<()> {
        if self.chat_busy.load(Ordering::SeqCst) {
            bail!("Agent 正在回复，等它说完");
        }
        let id = id.trim();
        if id.is_empty() {
            bail!("需要对话 id");
        }
        if id.starts_with("sidebar-") {
            if let Some(bvid) = self.sidebar_bvid_from_entry_id(id) {
                if self.sidebar_loop_active(&bvid) {
                    bail!("AI 陪看对话正在生成，等它结束");
                }
            }
        }
        let current = self
            .chat
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|chat| chat.id.clone()));
        let data: Option<String> = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .optional()?
        };
        let Some(data) = data else {
            bail!("对话不存在");
        };
        let is_current = current.as_deref() == Some(id);
        if is_current {
            let session = self.chat.lock().ok().and_then(|mut guard| guard.take());
            if let Some(session) = session {
                let _ = std::fs::remove_dir_all(&session.work_dir);
            }
            self.clear_agent_images();
            if let Ok(mut slot) = self.agent_work_dir.lock() {
                *slot = None;
            }
            if let Ok(mut slot) = self.agent.lock() {
                *slot = None;
            }
            self.set_current(None);
            self.set_state(FishState::Idle);
        } else if let Ok(saved) = serde_json::from_str::<SavedChat>(&data) {
            if !saved.work_dir.trim().is_empty() {
                let _ = std::fs::remove_dir_all(&saved.work_dir);
            }
        }
        {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.execute("DELETE FROM chats WHERE id = ?1", params![id])?;
            db.execute("DELETE FROM chat_messages WHERE chat_id = ?1", params![id])?;
            db.execute("DELETE FROM chat_message_deletes WHERE chat_id = ?1", params![id])?;
            db.execute("DELETE FROM chat_sync WHERE chat_id = ?1", params![id])?;
        }
        if is_current {
            let next: Option<String> = {
                let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
                db.query_row(
                    "SELECT id FROM chats ORDER BY updated_at DESC LIMIT 1",
                    [],
                    |row| row.get(0),
                )
                .optional()?
            };
            if let Some(next) = next {
                self.select_chat(&next)?;
            } else {
                self.reset_chat()?;
            }
        }
        self.publish();
        Ok(())
    }

    /// Delete every persisted conversation and its working directory, then
    /// start a fresh empty chat. Backs the 清空 button in 历史记录.
    pub fn clear_chats(&self) -> Result<usize> {
        if self.chat_busy.load(Ordering::SeqCst) {
            bail!("Agent 正在回复，等它说完");
        }
        if self
            .sidebar_enriching
            .lock()
            .map(|map| !map.is_empty())
            .unwrap_or(false)
        {
            bail!("AI 陪看对话正在生成，等它结束");
        }
        let work_dirs: Vec<String> = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            let mut statement = db.prepare("SELECT data FROM chats")?;
            let rows = statement
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            rows.into_iter()
                .filter_map(|data| serde_json::from_str::<SavedChat>(&data).ok())
                .map(|saved| saved.work_dir)
                .filter(|dir| !dir.trim().is_empty())
                .collect()
        };
        if let Ok(mut guard) = self.chat.lock() {
            if let Some(session) = guard.take() {
                let _ = std::fs::remove_dir_all(&session.work_dir);
            }
        }
        for dir in work_dirs {
            let _ = std::fs::remove_dir_all(&dir);
        }
        self.clear_agent_images();
        if let Ok(mut slot) = self.agent_work_dir.lock() {
            *slot = None;
        }
        let cleared = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            let cleared = db.execute("DELETE FROM chats", [])?;
            db.execute("DELETE FROM chat_messages", [])?;
            db.execute("DELETE FROM chat_message_deletes", [])?;
            db.execute("DELETE FROM chat_sync", [])?;
            cleared
        };
        if let Ok(mut slot) = self.live_chat_id.lock() {
            slot.clear();
        }
        let model = self.config().map(|config| config.model).unwrap_or_default();
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(AgentView::begin_chat(&model));
        }
        self.set_current(None);
        self.set_state(FishState::Idle);
        self.publish();
        Ok(cleared)
    }

    fn ai_work_active(&self) -> bool {
        if self.chat_busy.load(Ordering::SeqCst)
            || self.active_running.load(Ordering::SeqCst)
            || self.worker.load(Ordering::SeqCst)
            || self.worker_generation.load(Ordering::SeqCst) != 0
        {
            return true;
        }
        if self
            .sidebar_enriching
            .lock()
            .map(|map| !map.is_empty())
            .unwrap_or(true)
        {
            return true;
        }
        if self
            .sidebar_inflight
            .lock()
            .map(|list| !list.is_empty())
            .unwrap_or(true)
        {
            return true;
        }
        if self
            .sidebar_pending_says
            .lock()
            .map(|map| map.values().any(|items| !items.is_empty()))
            .unwrap_or(true)
        {
            return true;
        }
        false
    }

    fn prune_ai_caches(&self, cutoff_ms: i64, protected_bvids: &HashSet<String>) -> usize {
        let root = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let sidebar_dir = root.join("ai_sidebar");
        let frame_dir = crate::fishwatch::preview::frame_cache_dir();
        prune_old_cache_files(&sidebar_dir, cutoff_ms, Some(".json"), protected_bvids, false)
            + prune_old_cache_files(&frame_dir, cutoff_ms, None, protected_bvids, true)
    }

    /// Delete AI conversations whose last update is older than `ttl_ms`, plus
    /// their generated work dirs/images and stale sidebar/frame caches. Skips
    /// while any AI work is active and protects caches for currently open
    /// videos. Mirrors mobile AgentRetention/AgentStore.pruneExpired.
    pub fn cleanup_expired_ai(&self, ttl_ms: i64, protect_bvids: &[String]) -> Result<usize> {
        if ttl_ms <= 0 || self.ai_work_active() {
            return Ok(0);
        }
        let cutoff_ms = now_ms().saturating_sub(ttl_ms);
        let cutoff_sec = cutoff_ms / 1000;
        if cutoff_sec <= 0 {
            return Ok(0);
        }
        let mut protected: HashSet<String> = protect_bvids
            .iter()
            .map(|bvid| bvid.trim().to_string())
            .filter(|bvid| !bvid.is_empty())
            .collect();
        if let Ok(guard) = self.current.lock() {
            if let Some((bvid, _)) = guard.as_ref() {
                let bvid = bvid.trim();
                if !bvid.is_empty() {
                    protected.insert(bvid.to_string());
                }
            }
        }
        if let Ok(guard) = self.active_current.lock() {
            if let Some((bvid, _)) = guard.as_ref() {
                let bvid = bvid.trim();
                if !bvid.is_empty() {
                    protected.insert(bvid.to_string());
                }
            }
        }
        let current_chat = self.sidebar_current_chat_id().or_else(|| {
            self.live_chat_id
                .lock()
                .ok()
                .map(|id| id.trim().to_string())
                .filter(|id| !id.is_empty())
        });
        let rows: Vec<(String, i64, i64, String)> = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            let mut statement = db.prepare("SELECT id, created_at, updated_at, data FROM chats")?;
            let mapped = statement.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?;
            mapped.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut expired: Vec<(String, Option<SavedChat>)> = Vec::new();
        let mut surviving_bvids: HashSet<String> = protected.clone();
        for (id, created_at, updated_at, data) in rows {
            let saved = serde_json::from_str::<SavedChat>(&data).ok();
            let sidebar_bvid = saved.as_ref().and_then(saved_chat_sidebar_bvid);
            let stamp = created_at.max(updated_at);
            let is_open = current_chat.as_deref() == Some(id.as_str());
            let protected_video = sidebar_bvid
                .as_ref()
                .map(|bvid| protected.contains(bvid))
                .unwrap_or(false);
            if stamp > 0 && stamp < cutoff_sec && !is_open && !protected_video {
                expired.push((id, saved));
            } else if let Some(bvid) = sidebar_bvid {
                surviving_bvids.insert(bvid);
            }
        }
        if expired.is_empty() {
            self.prune_ai_caches(cutoff_ms, &surviving_bvids);
            return Ok(0);
        }
        let mut dropped_bvids: HashSet<String> = HashSet::new();
        for (_, saved) in &expired {
            if let Some(saved) = saved {
                if let Some(bvid) = saved_chat_sidebar_bvid(saved) {
                    if !surviving_bvids.contains(&bvid) {
                        dropped_bvids.insert(bvid);
                    }
                }
            }
        }
        {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            for (id, _) in &expired {
                let _ = db.execute("DELETE FROM chats WHERE id = ?1", params![id]);
                let _ = db.execute("DELETE FROM chat_messages WHERE chat_id = ?1", params![id]);
                let _ = db.execute(
                    "DELETE FROM chat_message_deletes WHERE chat_id = ?1",
                    params![id],
                );
                let _ = db.execute("DELETE FROM chat_sync WHERE chat_id = ?1", params![id]);
            }
        }
        for (_, saved) in &expired {
            if let Some(saved) = saved {
                for path in saved.images.values() {
                    remove_generated_agent_path(Path::new(path));
                }
                if !saved.work_dir.trim().is_empty() {
                    remove_generated_agent_path(Path::new(saved.work_dir.trim()));
                }
            }
        }
        for bvid in &dropped_bvids {
            let _ = std::fs::remove_file(self.sidebar_cache_path(bvid));
            self.sidebar_delete_paused_run(bvid);
            if let Ok(mut set) = self.sidebar_hidden.lock() {
                set.remove(bvid);
            }
            if let Ok(mut map) = self.sidebar_opened.lock() {
                map.remove(bvid);
            }
            if let Ok(mut map) = self.sidebar_bundles.lock() {
                map.remove(bvid);
            }
            if let Ok(mut map) = self.sidebar_generations.lock() {
                map.remove(bvid);
            }
        }
        let pruned = self.prune_ai_caches(cutoff_ms, &surviving_bvids);
        crate::debug_log(&format!(
            "ai retention sweep removed={} caches={pruned} ttl_ms={ttl_ms}",
            expired.len()
        ));
        Ok(expired.len())
    }

    fn persist_current_chat(&self) -> Result<()> {
        let guard = self
            .chat
            .lock()
            .map_err(|_| anyhow!("Agent 会话状态不可用"))?;
        if let Some(chat) = guard.as_ref() {
            // Sidebar conversations are owned and persisted by the sidebar
            // Agent loop; `persist_chat` would drop their bundle snapshot and
            // could overwrite a newer row with stale messages.
            if !chat.id.starts_with("sidebar-") {
                self.persist_chat(chat)?;
            }
        }
        Ok(())
    }

    fn persist_chat(&self, chat: &ChatSession) -> Result<()> {
        let has_user = chat
            .messages
            .iter()
            .any(|message| message.get("role").and_then(|value| value.as_str()) == Some("user"));
        if !has_user {
            return Ok(());
        }
        let agent = self
            .agent
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .unwrap_or_default();
        let mut images = HashMap::new();
        if let Ok(map) = self.agent_images.lock() {
            for step in &agent.steps {
                for image in &step.images {
                    if let Some(path) = map.get(&image.key) {
                        images.insert(image.key.clone(), path.to_string_lossy().to_string());
                    }
                }
            }
        }
        let messages = chat
            .messages
            .iter()
            .filter_map(strip_chat_images)
            .collect::<Vec<_>>();
        let saved = SavedChat {
            id: chat.id.clone(),
            title: chat.title.clone(),
            agent,
            messages,
            opened: chat.tools.opened.clone(),
            work_dir: chat.work_dir.to_string_lossy().to_string(),
            session: chat.session.clone(),
            tokens_in: chat.tools.total_in,
            tokens_out: chat.tools.total_out,
            tokens_cached: chat.tokens_cached,
            cost_cny: chat.cost_cny,
            model_ms: chat.model_ms,
            images,
            sidebar_bundle: None,
        };
        let data = serde_json::to_string(&saved)?;
        let mut db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
        db.execute(
            "INSERT INTO chats (id, title, created_at, updated_at, message_count, \
             tokens_in, tokens_out, tokens_cached, cost_cny, model_ms, data) \
             VALUES (?1, ?2, ?3, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, \
             updated_at = excluded.updated_at, message_count = excluded.message_count, \
             tokens_in = excluded.tokens_in, tokens_out = excluded.tokens_out, \
             tokens_cached = excluded.tokens_cached, cost_cny = excluded.cost_cny, \
             model_ms = excluded.model_ms, data = excluded.data",
            params![
                chat.id,
                chat.title,
                now(),
                chat.messages.len() as i64,
                chat.tools.total_in as i64,
                chat.tools.total_out as i64,
                chat.tokens_cached as i64,
                chat.cost_cny,
                chat.model_ms as i64,
                data
            ],
        )?;
        sync_chat_messages_db(&mut db, &saved.id, &saved.agent, now())?;
        Ok(())
    }

    /// Start a fresh conversation and release the old contact sheets.
    pub fn reset_chat(&self) -> Result<()> {
        if self.chat_busy.load(Ordering::SeqCst) {
            bail!("Agent 正在回复，等它说完");
        }
        let previous = self.chat.lock().ok().and_then(|mut guard| guard.take());
        if let Ok(mut slot) = self.live_chat_id.lock() {
            slot.clear();
        }
        if let Some(session) = previous {
            let sidebar = session.id.starts_with("sidebar-");
            let has_user = session
                .messages
                .iter()
                .any(|message| message.get("role").and_then(|value| value.as_str()) == Some("user"));
            if has_user {
                if !sidebar {
                    if let Err(error) = self.persist_chat(&session) {
                        crate::debug_log(&format!("agent chat persist failed: {error:#}"));
                    }
                }
            } else if !sidebar {
                let _ = std::fs::remove_dir_all(&session.work_dir);
            }
        }
        self.clear_agent_images();
        if let Ok(mut slot) = self.agent_work_dir.lock() {
            *slot = None;
        }
        let model = self.config().map(|config| config.model).unwrap_or_default();
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(AgentView::begin_chat(&model));
        }
        self.set_state(FishState::Idle);
        self.publish();
        Ok(())
    }

    /// Start the active patrol loop. It is independent from the chat and the
    /// legacy fish worker, so the owner can keep talking while it runs.
    pub fn active_start(&self, session: Arc<Session>) -> Result<()> {
        if self.active_running.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        let config = match self.config() {
            Ok(config) => config,
            Err(error) => {
                self.active_running.store(false, Ordering::SeqCst);
                return Err(error);
            }
        };
        if config.key.trim().is_empty() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("没有 API Key，不能开启主动巡逻");
            bail!("没有 API Key，不能开启主动巡逻");
        }
        self.active_cancel.store(false, Ordering::SeqCst);
        self.active_found.store(0, Ordering::SeqCst);
        self.active_skipped.store(0, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut usage) = self.active_usage.lock() {
            *usage = ActiveUsage::default();
        }
        if let Ok(mut trace) = self.active_trace.lock() {
            let mut view = AgentView::begin("主动巡逻", &config.model);
            view.system_prompt = ACTIVE_SYSTEM_PROMPT.to_string();
            view.note = "正在找候选…".to_string();
            *trace = Some(view);
        }
        self.active_set_note("准备巡逻…");
        let Some(engine) = self.self_ref.lock().ok().and_then(|slot| slot.upgrade()) else {
            self.active_running.store(false, Ordering::SeqCst);
            bail!("引擎未初始化");
        };
        let spawned = std::thread::Builder::new()
            .name("fish-active".into())
            .spawn(move || engine.active_loop(config, session));
        if spawned.is_err() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("无法启动主动巡逻线程");
            bail!("无法启动主动巡逻线程");
        }
        self.publish();
        Ok(())
    }

    /// Start a one-shot 热门分析: analyse the top `limit` videos of the 全站
    /// (`rid = 0`) or one 分区 ranking, in rank order, and build a Markdown
    /// report. It shares the active-job slot with the retired patrol.
    pub fn active_ranking_start(
        &self,
        session: Arc<Session>,
        rid: i64,
        limit: usize,
        label: &str,
    ) -> Result<()> {
        if self.active_running.swap(true, Ordering::SeqCst) {
            bail!("已有主动任务在运行，请先停止");
        }
        let config = match self.config() {
            Ok(config) => config,
            Err(error) => {
                self.active_running.store(false, Ordering::SeqCst);
                return Err(error);
            }
        };
        if config.key.trim().is_empty() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("没有 API Key，不能分析热门");
            bail!("没有 API Key，不能分析热门");
        }
        let limit = limit.clamp(1, 15);
        let label = clip(label.trim(), 40);
        let label = if label.is_empty() {
            if rid == 0 {
                "全站热门".to_string()
            } else {
                format!("分区热门（rid {rid}）")
            }
        } else {
            label
        };
        self.active_cancel.store(false, Ordering::SeqCst);
        self.active_found.store(0, Ordering::SeqCst);
        self.active_skipped.store(0, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut usage) = self.active_usage.lock() {
            *usage = ActiveUsage::default();
        }
        if let Ok(mut report) = self.active_report.lock() {
            *report = None;
        }
        if let Ok(mut trace) = self.active_trace.lock() {
            let mut view = AgentView::begin("热门分析", &config.model);
            view.system_prompt = RANKING_SYSTEM_PROMPT.to_string();
            view.note = "准备读取排行榜…".to_string();
            *trace = Some(view);
        }
        self.active_set_note(format!("准备分析{label}前 {limit} 个视频…"));
        let Some(engine) = self.self_ref.lock().ok().and_then(|slot| slot.upgrade()) else {
            self.active_running.store(false, Ordering::SeqCst);
            bail!("引擎未初始化");
        };
        let spawned = std::thread::Builder::new()
            .name("fish-ranking".into())
            .spawn(move || engine.active_ranking_loop(config, session, rid, limit, label));
        if spawned.is_err() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("无法启动热门分析线程");
            bail!("无法启动热门分析线程");
        }
        self.publish();
        Ok(())
    }

    /// Start a one-shot analysis of one owner-provided BV. The 主动 tab uses
    /// this instead of a ranking batch: one video, one trace, one report.
    pub fn active_video_start(&self, session: Arc<Session>, bvid: &str, mode: &str) -> Result<()> {
        if self.active_running.swap(true, Ordering::SeqCst) {
            bail!("已有主动任务在运行，请先停止");
        }
        let bvid = bvid.trim().to_string();
        if bvid.len() < 10 || !bvid.starts_with("BV") {
            self.active_running.store(false, Ordering::SeqCst);
            bail!("请输入有效的 BV 号");
        }
        let mode = match mode.trim() {
            "agent" | "advanced" => "agent",
            _ => "fast",
        }
        .to_string();
        if let Ok(mut slot) = self.active_mode.lock() {
            *slot = mode.clone();
        }
        let config = match self.config() {
            Ok(config) => config,
            Err(error) => {
                self.active_running.store(false, Ordering::SeqCst);
                return Err(error);
            }
        };
        if config.key.trim().is_empty() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("没有 API Key，不能分析视频");
            bail!("没有 API Key，不能分析视频");
        }
        self.active_cancel.store(false, Ordering::SeqCst);
        self.active_found.store(0, Ordering::SeqCst);
        self.active_skipped.store(0, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut usage) = self.active_usage.lock() {
            *usage = ActiveUsage::default();
        }
        if let Ok(mut report) = self.active_report.lock() {
            *report = None;
        }
        if let Ok(mut trace) = self.active_trace.lock() {
            let mut view = AgentView::begin(
                if mode == "fast" { "快速分析" } else { "进阶分析" },
                &config.model,
            );
            view.system_prompt = if mode == "fast" {
                FAST_VIDEO_SYSTEM_PROMPT.to_string()
            } else {
                ACTIVE_AGENT_SYSTEM_PROMPT.to_string()
            };
            view.note = "准备读取视频…".to_string();
            *trace = Some(view);
        }
        self.active_set_note(format!(
            "准备{} {bvid}…",
            if mode == "fast" { "快速分析" } else { "进阶分析" }
        ));
        let Some(engine) = self.self_ref.lock().ok().and_then(|slot| slot.upgrade()) else {
            self.active_running.store(false, Ordering::SeqCst);
            bail!("引擎未初始化");
        };
        let spawned = std::thread::Builder::new()
            .name("fish-video".into())
            .spawn(move || {
                if mode == "fast" {
                    engine.active_video_fast_loop(config, session, bvid);
                } else {
                    engine.active_video_loop(config, session, bvid);
                }
            });
        if spawned.is_err() {
            self.active_running.store(false, Ordering::SeqCst);
            self.active_set_note("无法启动视频分析线程");
            bail!("无法启动视频分析线程");
        }
        self.publish();
        Ok(())
    }

    /// Start one 赛博湖泊 montage. The worker is global: only one montage runs
    /// at a time, and the UI reads its state from [`FishSnapshot::montage`].
    pub fn montage_start(&self, session: Arc<Session>, request: montage::MontageRequest) -> Result<()> {
        let config = self.config()?;
        montage::start(session, config.watch.ffmpeg.clone(), request)
    }

    pub fn montage_cancel(&self) {
        montage::cancel();
    }

    pub fn montage_list(&self) -> Vec<montage::MontageEntry> {
        montage::list()
    }

    pub fn montage_delete(&self, id: &str) -> Result<()> {
        montage::delete(id)
    }

    /// Ask the patrol loop to stop after the current step.
    pub fn active_stop(&self) {
        self.active_cancel.store(true, Ordering::SeqCst);
        self.active_set_note("正在停止巡逻…");
        if !self.active_running.load(Ordering::SeqCst) {
            self.active_set_note("巡逻已停止");
        }
    }

    /// Clear the patrol's own cache: videos it already evaluated, today's
    /// findings, the run trace and the run token counters. Real watch history,
    /// taste memory and verdicts are deliberately kept — this only makes the
    /// patrol willing to look at the same videos again.
    pub fn active_clear_cache(&self) -> Result<usize> {
        if self.active_running.load(Ordering::SeqCst) {
            bail!("请先停止巡逻，再清空缓存");
        }
        let removed = {
            let db = self.lock_db()?;
            let findings = db.execute("DELETE FROM active_findings", [])?;
            db.execute("DELETE FROM active_seen", [])?;
            findings
        };
        self.active_found.store(0, Ordering::SeqCst);
        self.active_skipped.store(0, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut usage) = self.active_usage.lock() {
            *usage = ActiveUsage::default();
        }
        if let Ok(mut report) = self.active_report.lock() {
            *report = None;
        }
        if let Ok(mut trace) = self.active_trace.lock() {
            *trace = None;
        }
        self.active_set_note("缓存已清空，可以重新开始巡逻");
        self.publish();
        Ok(removed)
    }

    /// Newest active findings first.
    pub fn active_findings(&self, limit: usize) -> Result<Vec<ActiveFinding>> {
        let db = self.lock_db()?;
        let mut statement = db.prepare(
            "SELECT id, bvid, title, up_name, cover, score, verdict, one_line, why_you, \
             highlights_json, best_segment, time_cost_min, risks_json, tags_json, \
             confidence, created_at, status FROM active_findings \
             ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = statement.query_map(params![limit as i64], |row| {
            let highlights: String = row.get(9)?;
            let risks: String = row.get(12)?;
            let tags: String = row.get(13)?;
            Ok(ActiveFinding {
                id: row.get(0)?,
                bvid: row.get(1)?,
                title: row.get(2)?,
                up_name: row.get(3)?,
                cover: row.get(4)?,
                score: row.get(5)?,
                verdict: row.get(6)?,
                one_line: row.get(7)?,
                why_you: row.get(8)?,
                dimensions: Vec::new(),
                highlights: serde_json::from_str(&highlights).unwrap_or_default(),
                best_segment: row.get(10)?,
                time_cost_min: row.get::<_, i64>(11)?.max(0) as u32,
                risks: serde_json::from_str(&risks).unwrap_or_default(),
                tags: serde_json::from_str(&tags).unwrap_or_default(),
                confidence: row.get(14)?,
                created_at: row.get(15)?,
                status: row.get(16)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Mark an active finding as saved / ignored (or back to new).
    pub fn active_feedback(&self, id: i64, status: &str) -> Result<()> {
        let status = match status.trim() {
            "saved" | "ignored" | "new" => status.trim(),
            _ => bail!("未知状态：{status}"),
        };
        {
            let db = self.lock_db()?;
            db.execute(
                "UPDATE active_findings SET status = ?1 WHERE id = ?2",
                params![status, id],
            )?;
        }
        // Saving / ignoring a finding is the only explicit taste signal the
        // patrol gets, so fold its tags into the taste profile immediately.
        if status != "new" {
            if let Err(error) = self.learn_taste(id, status == "saved") {
                crate::debug_log(&format!("active taste learn failed: {error:#}"));
            }
        }
        Ok(())
    }

    /// Add a finding's tags to likes/dislikes. Newest tags win, duplicates are
    /// ignored, and the list stays short enough for the prompt budget.
    fn learn_taste(&self, id: i64, liked: bool) -> Result<()> {
        let tags_json: String = {
            let db = self.lock_db()?;
            db.query_row(
                "SELECT tags_json FROM active_findings WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )?
        };
        let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
        self.learn_tags_taste(&tags, liked)
    }

    /// Fold any topic / quality tags into the taste profile. Poster feedback
    /// uses the same path as saved patrol findings, so both signals agree.
    pub fn learn_tags_taste(&self, tags: &[String], liked: bool) -> Result<()> {
        let tags: Vec<String> = tags
            .iter()
            .map(|tag| tag.trim().to_string())
            .filter(|tag| !tag.is_empty())
            .collect();
        if tags.is_empty() {
            return Ok(());
        }
        let key = if liked { "likes" } else { "dislikes" };
        let opposite = if liked { "dislikes" } else { "likes" };
        let mut taste = self.taste_get()?;
        // A saved finding overrides an earlier dislike of the same tag, and
        // vice versa, so the profile never says both at once.
        let mut opposite_items: Vec<String> = taste
            .get(opposite)
            .and_then(|value| value.as_array())
            .map(|array| {
                array
                    .iter()
                    .filter_map(|item| item.as_str())
                    .map(|item| item.trim().to_string())
                    .filter(|item| !item.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        opposite_items.retain(|item| !tags.iter().any(|tag| tag == item));
        taste[opposite] = serde_json::json!(opposite_items);
        let mut items: Vec<String> = taste
            .get(key)
            .and_then(|value| value.as_array())
            .map(|array| {
                array
                    .iter()
                    .filter_map(|item| item.as_str())
                    .map(|item| item.trim().to_string())
                    .filter(|item| !item.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        for tag in tags {
            if items.iter().any(|item| item == &tag) {
                continue;
            }
            items.push(tag);
        }
        if items.len() > 40 {
            items.drain(0..items.len() - 40);
        }
        taste[key] = serde_json::json!(items);
        self.taste_set(taste)
    }

    pub fn taste_get(&self) -> Result<serde_json::Value> {
        let db = self.lock_db()?;
        let raw: Option<String> = db
            .query_row("SELECT v FROM kv WHERE k = 'agent_taste'", [], |row| row.get(0))
            .optional()?;
        Ok(raw
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_else(|| {
                serde_json::json!({ "likes": [], "dislikes": [], "notes": "" })
            }))
    }

    pub fn taste_set(&self, value: serde_json::Value) -> Result<()> {
        if !value.is_object() {
            bail!("口味必须是 JSON 对象");
        }
        let text = serde_json::to_string(&value)?;
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO kv (k, v) VALUES ('agent_taste', ?1) \
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![text],
        )?;
        Ok(())
    }

    fn taste_text(&self) -> String {
        self.taste_get()
            .ok()
            .and_then(|value| serde_json::to_string(&value).ok())
            .map(|text| clip(&text, 1_200))
            .unwrap_or_default()
    }

    fn active_loop(&self, config: EngineConfig, session: Arc<Session>) {
        let mut found = 0u32;
        while !self.active_cancel.load(Ordering::SeqCst) {
            self.active_set_note("正在找候选…");
            self.active_trace_note("正在找候选…");
            let candidates_started = Instant::now();
            let candidates = runtime().block_on(agent_tools::fetch_candidates(
                &session, "home", 0, 12,
            ));
            let candidates_ms = candidates_started.elapsed().as_millis() as u64;
            let videos = match candidates {
                Ok(list) => list.videos,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 120);
                    self.active_trace_tool(
                        "list_videos",
                        "推荐视频",
                        "failed",
                        reason.clone(),
                        serde_json::json!({ "source": "home", "limit": 12 }),
                        serde_json::json!({ "error": reason }),
                        candidates_ms,
                        0,
                    );
                    self.active_trace_mark("error", format!("找候选失败：{reason}"));
                    self.active_set_note(format!("找候选失败：{reason}"));
                    if !self.active_sleep(10) {
                        break;
                    }
                    continue;
                }
            };
            self.active_trace_note(format!("已找到 {} 条候选，正在挑选…", videos.len()));
            let mut picked = None;
            for video in &videos {
                if self.active_cancel.load(Ordering::SeqCst) {
                    break;
                }
                if self.is_watched(&video.bvid).unwrap_or(false)
                    || self.active_seen(&video.bvid)
                {
                    self.active_skipped.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                picked = Some(video.clone());
                break;
            }
            let Some(video) = picked else {
                self.active_trace_note("暂时没有新候选，稍后再试");
                self.active_set_note("暂时没有新候选，稍后再试");
                if !self.active_sleep(20) {
                    break;
                }
                continue;
            };
            self.mark_active_seen(&video.bvid);
            self.set_active_current(Some((video.bvid.clone(), video.title.clone())));
            self.active_trace_begin_video(&video, &videos, candidates_ms);
            self.active_set_note(format!("正在看《{}》…", clip(&video.title, 30)));
            let open_started = Instant::now();
            let opened = runtime().block_on(agent_tools::open_video(
                &session,
                &self.conclusion_gate,
                &video.bvid,
                30,
            ));
            let open_ms = open_started.elapsed().as_millis() as u64;
            let opened = match opened {
                Ok(opened) => opened,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 120);
                    self.active_trace_tool(
                        "open_video",
                        "视频信息",
                        "failed",
                        reason.clone(),
                        serde_json::json!({ "bvid": video.bvid }),
                        serde_json::json!({ "error": reason }),
                        open_ms,
                        0,
                    );
                    self.active_trace_mark("error", format!("读取失败：{reason}"));
                    self.active_skipped.fetch_add(1, Ordering::SeqCst);
                    self.active_set_note(format!("读取失败：{reason}"));
                    if !self.active_sleep(8) {
                        break;
                    }
                    continue;
                }
            };
            if let Ok(mut guard) = self.active_trace.lock() {
                if let Some(view) = guard.as_mut() {
                    view.set_video(
                        &opened.bvid,
                        &opened.title,
                        &opened.up_name,
                        &opened.cover,
                        opened.duration_s,
                    );
                    view.updated_at = now();
                }
            }
            self.active_trace_tool(
                "open_video",
                "视频信息",
                "ok",
                format!(
                    "{} · {} · 字幕 {} 句 · 评论 {} 条",
                    clip(&opened.title, 60),
                    mmss(opened.duration_s),
                    opened.cues.len(),
                    opened.comments.len()
                ),
                serde_json::json!({ "bvid": opened.bvid }),
                serde_json::json!({
                    "bvid": opened.bvid,
                    "title": opened.title,
                    "up_name": opened.up_name,
                    "duration": mmss(opened.duration_s),
                    "duration_s": opened.duration_s,
                    "view": opened.view,
                    "tname": opened.tname,
                    "desc": clip(&opened.desc, 600),
                    "comments_total": opened.comments_total,
                    "subtitle_cues": opened.cues.len(),
                }),
                open_ms,
                0,
            );
            self.active_trace_tool(
                "subtitles",
                "字幕",
                if opened.cues.is_empty() { "skipped" } else { "ok" },
                if opened.cues.is_empty() {
                    "无官方字幕".to_string()
                } else {
                    format!("{} 句官方字幕", opened.cues.len())
                },
                serde_json::json!({ "bvid": opened.bvid, "window_s": opened.duration_s }),
                serde_json::json!({
                    "count": opened.cues.len(),
                    "cues": opened.cues.iter().take(8).map(|cue| {
                        serde_json::json!({
                            "at": mmss(cue.start_s.max(0.0) as u64),
                            "text": clip(&cue.text, 200),
                        })
                    }).collect::<Vec<_>>(),
                }),
                0,
                0,
            );
            self.active_trace_tool(
                "comments",
                "评论",
                if opened.comments.is_empty() { "skipped" } else { "ok" },
                format!("{} 条热门评论", opened.comments.len()),
                serde_json::json!({ "bvid": opened.bvid, "sort": "hot", "limit": 30 }),
                serde_json::json!({
                    "count": opened.comments.len(),
                    "total": opened.comments_total,
                    "items": opened.comments.iter().take(5).map(|comment| {
                        serde_json::json!({
                            "user": comment.user,
                            "like": comment.like,
                            "text": clip(&comment.text, 300),
                        })
                    }).collect::<Vec<_>>(),
                }),
                0,
                0,
            );
            self.active_set_note("正在看弹幕反应…");
            self.active_trace_note("正在看弹幕反应…");
            let danmaku_started = Instant::now();
            let (peaks, peak_items) = self.active_danmaku_peaks(&session, &opened);
            let danmaku_ms = danmaku_started.elapsed().as_millis() as u64;
            self.active_trace_tool(
                "danmaku",
                "弹幕",
                if peak_items.is_empty() { "skipped" } else { "ok" },
                if peak_items.is_empty() {
                    "没有弹幕".to_string()
                } else {
                    format!("{} 个高能片段", peak_items.len())
                },
                serde_json::json!({ "bvid": opened.bvid, "window_s": 30 }),
                serde_json::json!({
                    "count": peak_items.len(),
                    "peaks": peak_items,
                }),
                danmaku_ms,
                0,
            );
            let taste = self.taste_text();
            let (system, user) = active_prompt(&opened, &taste, &peaks);
            self.active_trace_user_prompt(&user);
            self.active_set_note("正在提炼重点…");
            self.active_trace_note("正在提炼重点…");
            let think_id = self.active_trace_think_running(
                &config.model,
                "综合字幕、评论和弹幕判断是否值得看",
            );
            let ask_started = Instant::now();
            let asked =
                runtime().block_on(self.ask(&config, &config.model, &system, &user, 800));
            let ask_ms = ask_started.elapsed().as_millis() as u64;
            let asked = match asked {
                Ok(asked) => asked,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 160);
                    self.active_trace_think_done(
                        &think_id,
                        "failed",
                        reason.clone(),
                        String::new(),
                        ask_ms,
                        0,
                    );
                    self.active_trace_mark("error", format!("模型失败：{reason}"));
                    self.active_skipped.fetch_add(1, Ordering::SeqCst);
                    self.active_set_note(format!("模型失败：{reason}"));
                    if !self.active_sleep(8) {
                        break;
                    }
                    continue;
                }
            };
            self.active_usage_add(&asked);
            self.active_trace_think_done(
                &think_id,
                "ok",
                format!(
                    "输入 {} · 输出 {} · 缓存 {} tok",
                    asked.tokens_in, asked.tokens_out, asked.tokens_cached
                ),
                String::new(),
                ask_ms,
                asked.tokens_in.saturating_add(asked.tokens_out),
            );
            let Some(finding) = parse_active_finding(&asked.content, &opened) else {
                self.active_trace_tool(
                    "save_finding",
                    "收件箱",
                    "failed",
                    "模型没有返回结构化结果",
                    serde_json::json!({ "bvid": opened.bvid }),
                    serde_json::json!({ "error": "模型没有返回结构化结果" }),
                    0,
                    0,
                );
                self.active_trace_mark("error", "模型没有返回结构化结果");
                self.active_skipped.fetch_add(1, Ordering::SeqCst);
                self.active_set_note("模型没有返回结构化结果");
                if !self.active_sleep(8) {
                    break;
                }
                continue;
            };
            // The inbox is for things worth spending time on; negative verdicts
            // stay out of it instead of becoming noise the owner must clear.
            if finding.verdict == "不值得" || finding.score < 4.0 {
                self.active_trace_tool(
                    "save_finding",
                    "收件箱",
                    "skipped",
                    format!("跳过：{}", finding.one_line),
                    serde_json::json!({ "bvid": opened.bvid }),
                    serde_json::json!({
                        "score": finding.score,
                        "verdict": finding.verdict,
                        "one_line": finding.one_line,
                    }),
                    0,
                    0,
                );
                self.active_trace_mark("done", format!("跳过：{}", finding.one_line));
                self.active_skipped.fetch_add(1, Ordering::SeqCst);
                self.active_set_note(format!("跳过：{}", finding.one_line));
                self.publish();
                if !self.active_sleep(6) {
                    break;
                }
                continue;
            }
            match self.save_active_finding(&finding) {
                Ok(()) => {
                    self.active_trace_tool(
                        "save_finding",
                        "收件箱",
                        "ok",
                        "已放入发现收件箱",
                        serde_json::json!({ "bvid": opened.bvid }),
                        serde_json::json!({
                            "score": finding.score,
                            "verdict": finding.verdict,
                            "one_line": finding.one_line,
                            "why_you": finding.why_you,
                            "highlights": finding.highlights,
                            "best_segment": finding.best_segment,
                            "time_cost_min": finding.time_cost_min,
                            "risks": finding.risks,
                            "tags": finding.tags,
                        }),
                        0,
                        0,
                    );
                    self.active_trace_finding(&finding);
                    found = found.saturating_add(1);
                    self.active_found.store(found as u64, Ordering::SeqCst);
                    self.active_set_note(format!("发现：{}", finding.one_line));
                    self.publish();
                }
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 120);
                    self.active_trace_tool(
                        "save_finding",
                        "收件箱",
                        "failed",
                        reason.clone(),
                        serde_json::json!({ "bvid": opened.bvid }),
                        serde_json::json!({ "error": reason }),
                        0,
                        0,
                    );
                    self.active_trace_mark("error", format!("保存发现失败：{reason}"));
                    self.active_set_note(format!("保存发现失败：{reason}"));
                }
            }
            // Keep patrolling until the owner stops it. The pace comes from the
            // 养鱼 interval setting, with a floor so it stays low-frequency.
            let pace = (config.interval_ms / 1_000).clamp(60, 600);
            if !self.active_sleep(pace) {
                break;
            }
        }
        self.active_running.store(false, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                if view.state == "running" {
                    view.state = "cancelled".to_string();
                    view.note = "巡逻已停止".to_string();
                    view.updated_at = now();
                }
            }
        }
        self.active_set_note("巡逻已停止");
        self.publish();
    }

    /// One-shot counterpart to [`FishEngine::active_loop`]: walk the ranking
    /// from rank 1 down, analyse each video, and publish a Markdown report.
    fn active_ranking_loop(
        &self,
        config: EngineConfig,
        session: Arc<Session>,
        rid: i64,
        limit: usize,
        label: String,
    ) {
        let mut entries: Vec<RankingEntry> = Vec::new();
        let mut failures: Vec<(usize, String)> = Vec::new();
        let mut stopped = false;
        self.active_set_note("正在读取排行榜…");
        let videos = match runtime().block_on(session.ranking(rid)) {
            Ok(videos) => videos,
            Err(error) => {
                let reason = clip(&format!("{error:#}"), 160);
                self.active_set_note(format!("读取排行榜失败：{reason}"));
                self.active_running.store(false, Ordering::SeqCst);
                self.set_active_current(None);
                self.publish();
                return;
            }
        };
        let total = videos.len().min(limit);
        if total == 0 {
            self.active_set_note("排行榜没有可分析的视频");
            self.active_running.store(false, Ordering::SeqCst);
            self.publish();
            return;
        }
        let videos: Vec<_> = videos.into_iter().take(total).collect();
        for (index, video) in videos.iter().enumerate() {
            if self.active_cancel.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            let rank = index + 1;
            self.set_active_current(Some((video.bvid.clone(), video.title.clone())));
            self.active_set_note(format!(
                "第 {rank}/{total} 个：读取《{}》…",
                clip(&video.title, 24)
            ));
            self.publish();
            let opened = match runtime().block_on(agent_tools::open_video(
                &session,
                &self.conclusion_gate,
                &video.bvid,
                24,
            )) {
                Ok(opened) => opened,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 120);
                    failures.push((rank, format!("{}：{reason}", clip(&video.title, 40))));
                    self.active_skipped.fetch_add(1, Ordering::SeqCst);
                    self.active_set_note(format!("第 {rank}/{total} 个读取失败：{reason}"));
                    self.publish();
                    continue;
                }
            };
            if self.active_cancel.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            self.active_set_note(format!("第 {rank}/{total} 个：看弹幕和评论…"));
            self.publish();
            let (peaks, _) = self.active_danmaku_peaks(&session, &opened);
            if self.active_cancel.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            let (system, user) = ranking_prompt(&opened, &peaks, rank, total);
            self.active_set_note(format!("第 {rank}/{total} 个：提炼哪里好看…"));
            self.publish();
            let asked =
                match runtime().block_on(self.ask(&config, &config.model, &system, &user, 800)) {
                Ok(asked) => asked,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 120);
                    failures.push((rank, format!("{}：{reason}", clip(&video.title, 40))));
                    self.active_skipped.fetch_add(1, Ordering::SeqCst);
                    self.active_set_note(format!("第 {rank}/{total} 个模型失败：{reason}"));
                    self.publish();
                    continue;
                }
            };
            self.active_usage_add(&asked);
            let Some(finding) = parse_active_finding(&asked.content, &opened) else {
                failures.push((
                    rank,
                    format!("{}：模型没有返回结构化结果", clip(&video.title, 40)),
                ));
                self.active_skipped.fetch_add(1, Ordering::SeqCst);
                self.active_set_note(format!("第 {rank}/{total} 个：模型没有返回结构化结果"));
                self.publish();
                continue;
            };
            entries.push(RankingEntry {
                rank,
                duration_s: opened.duration_s,
                view: opened.view,
                finding,
            });
            self.active_found.store(entries.len() as u64, Ordering::SeqCst);
            let report = self.ranking_report(
                &label,
                total,
                &config.model,
                &self.active_usage_snapshot(),
                &entries,
                &failures,
                false,
            );
            if let Ok(mut slot) = self.active_report.lock() {
                *slot = Some(report);
            }
            self.active_set_note(format!("已完成 {}/{}", entries.len(), total));
            self.publish();
        }
        let usage = self.active_usage_snapshot();
        let report = self.ranking_report(
            &label,
            total,
            &config.model,
            &usage,
            &entries,
            &failures,
            stopped,
        );
        if let Ok(mut slot) = self.active_report.lock() {
            *slot = Some(report);
        }
        self.active_running.store(false, Ordering::SeqCst);
        self.set_active_current(None);
        if let Ok(mut trace) = self.active_trace.lock() {
            if let Some(view) = trace.as_mut() {
                view.state = if stopped { "cancelled" } else { "done" }.to_string();
                view.note = if stopped {
                    format!("已停止，完成 {}/{}", entries.len(), total)
                } else {
                    format!("报告完成：{}/{} 个视频", entries.len(), total)
                };
                view.updated_at = now();
            }
        }
        self.active_set_note(if stopped {
            format!("已停止，完成 {}/{}", entries.len(), total)
        } else {
            format!("报告完成：{}/{} 个视频", entries.len(), total)
        });
        self.publish();
    }

    /// One owner-provided BV: read the video, gather evidence, ask the model,
    /// and keep the whole transcript for the 主动 page.
    fn active_video_fast_loop(&self, config: EngineConfig, session: Arc<Session>, bvid: String) {
        let open_started = Instant::now();
        self.set_active_current(Some((bvid.clone(), String::new())));
        self.active_set_note("快速分析：读取视频信息…");
        self.active_trace_note("快速分析：读取视频信息…");
        self.publish();
        let opened = match runtime().block_on(agent_tools::open_video(
            &session,
            &self.conclusion_gate,
            &bvid,
            30,
        )) {
            Ok(opened) => opened,
            Err(error) => {
                let reason = clip(&format!("{error:#}"), 240);
                let ms = open_started.elapsed().as_millis() as u64;
                self.active_trace_tool(
                    "open_video",
                    "视频信息",
                    "failed",
                    reason.clone(),
                    serde_json::json!({ "bvid": bvid }),
                    serde_json::json!({ "error": reason }),
                    ms,
                    0,
                );
                self.active_trace_mark("error", format!("读取失败：{reason}"));
                self.finish_active_video_error(
                    "fast",
                    &bvid,
                    &format!("读取视频信息失败：{reason}"),
                );
                return;
            }
        };
        let open_ms = open_started.elapsed().as_millis() as u64;
        self.set_active_current(Some((bvid.clone(), opened.title.clone())));
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.set_video(
                    &opened.bvid,
                    &opened.title,
                    &opened.up_name,
                    &opened.cover,
                    opened.duration_s,
                );
                view.note = format!("快速分析《{}》…", clip(&opened.title, 30));
                view.updated_at = now();
            }
        }
        self.active_trace_tool(
            "open_video",
            "视频信息",
            "ok",
            format!(
                "{} · {} · 字幕 {} 句 · 评论 {} 条",
                clip(&opened.title, 60),
                mmss(opened.duration_s),
                opened.cues.len(),
                opened.comments.len()
            ),
            serde_json::json!({ "bvid": opened.bvid }),
            serde_json::json!({
                "bvid": opened.bvid,
                "title": opened.title,
                "up_name": opened.up_name,
                "duration": mmss(opened.duration_s),
                "duration_s": opened.duration_s,
                "view": opened.view,
                "tname": opened.tname,
                "desc": clip(&opened.desc, 600),
                "comments_total": opened.comments_total,
                "subtitle_cues": opened.cues.len(),
            }),
            open_ms,
            0,
        );
        self.active_trace_tool(
            "subtitles",
            "字幕",
            if opened.cues.is_empty() { "skipped" } else { "ok" },
            if opened.cues.is_empty() {
                "无官方字幕".to_string()
            } else {
                format!("{} 句官方字幕", opened.cues.len())
            },
            serde_json::json!({ "bvid": opened.bvid, "window_s": opened.duration_s }),
            serde_json::json!({
                "count": opened.cues.len(),
                "cues": opened.cues.iter().take(8).map(|cue| {
                    serde_json::json!({
                        "at": mmss(cue.start_s.max(0.0) as u64),
                        "text": clip(&cue.text, 200),
                    })
                }).collect::<Vec<_>>(),
            }),
            0,
            0,
        );
        self.active_trace_tool(
            "comments",
            "评论",
            if opened.comments.is_empty() { "skipped" } else { "ok" },
            format!("{} 条热门评论", opened.comments.len()),
            serde_json::json!({ "bvid": opened.bvid, "sort": "hot", "limit": 30 }),
            serde_json::json!({
                "count": opened.comments.len(),
                "total": opened.comments_total,
                "items": opened.comments.iter().take(5).map(|comment| {
                    serde_json::json!({
                        "user": comment.user,
                        "like": comment.like,
                        "text": clip(&comment.text, 300),
                    })
                }).collect::<Vec<_>>(),
            }),
            0,
            0,
        );
        self.active_set_note("快速分析：合并弹幕材料…");
        self.active_trace_note("快速分析：合并弹幕材料…");
        self.publish();
        let danmaku_started = Instant::now();
        let (peaks, peak_items) = self.active_danmaku_peaks(&session, &opened);
        let peak_count = peak_items.len();
        let danmaku_ms = danmaku_started.elapsed().as_millis() as u64;
        self.active_trace_tool(
            "danmaku",
            "弹幕",
            if peak_items.is_empty() { "skipped" } else { "ok" },
            if peak_items.is_empty() {
                "没有弹幕".to_string()
            } else {
                format!("{} 个高能片段", peak_items.len())
            },
            serde_json::json!({ "bvid": opened.bvid, "window_s": 30 }),
            serde_json::json!({
                "count": peak_count,
                "peaks": peak_items,
            }),
            danmaku_ms,
            0,
        );
        let (system, user) = fast_video_prompt(&opened, &peaks);
        self.active_trace_user_prompt(&user);
        self.active_set_note("快速分析：一次模型总结…");
        self.active_trace_note("快速分析：一次模型总结…");
        self.publish();
        let think_id = self.active_trace_think_running(
            &config.model,
            "字幕 + 评论 + 弹幕，一次生成时间推荐",
        );
        let ask_started = Instant::now();
        let asked = match runtime().block_on(self.ask(
            &config,
            &config.model,
            &system,
            &user,
            6_000,
        )) {
            Ok(asked) => asked,
            Err(error) => {
                let reason = clip(&format!("{error:#}"), 240);
                let ask_ms = ask_started.elapsed().as_millis() as u64;
                self.active_trace_think_done(
                    &think_id,
                    "failed",
                    reason.clone(),
                    String::new(),
                    ask_ms,
                    0,
                );
                self.active_trace_tool(
                    "analysis",
                    "模型分析",
                    "failed",
                    reason.clone(),
                    serde_json::json!({ "bvid": opened.bvid }),
                    serde_json::json!({ "error": reason }),
                    ask_ms,
                    0,
                );
                self.active_trace_mark("error", format!("模型失败：{reason}"));
                self.finish_active_video_error("fast", &opened.bvid, &format!("模型调用失败：{reason}"));
                return;
            }
        };
        let ask_ms = ask_started.elapsed().as_millis() as u64;
        self.active_usage_add(&asked);
        let tokens = asked.tokens_in.saturating_add(asked.tokens_out);
        let thought = if asked.reasoning.trim().is_empty() {
            format!(
                "模型没有返回 reasoning，下面是原始结构化输出：\n\n{}",
                clip(&asked.content, 12_000)
            )
        } else {
            asked.reasoning.clone()
        };
        self.active_trace_think_done(
            &think_id,
            "ok",
            format!(
                "输入 {} · 输出 {} · 缓存 {} tok",
                asked.tokens_in, asked.tokens_out, asked.tokens_cached
            ),
            thought,
            ask_ms,
            tokens,
        );
        let Some(mut finding) = parse_active_finding(&asked.content, &opened) else {
            let reason = "模型没有返回结构化结果";
            self.active_trace_tool(
                "analysis",
                "模型分析",
                "failed",
                reason,
                serde_json::json!({ "bvid": opened.bvid }),
                serde_json::json!({ "raw": clip(&asked.content, 4_000) }),
                0,
                0,
            );
            self.active_trace_mark("error", reason);
            self.finish_active_video_error("fast", &opened.bvid, reason);
            return;
        };
        if !material_has_time_anchor(&opened, peak_count, 0) {
            finding.highlights.clear();
            finding.best_segment.clear();
            finding.time_cost_min = 0;
        }
        self.active_trace_finding(&finding);
        let report = format_video_report(&opened.bvid, &opened, &finding, peak_count, 0);
        let state = if finding.highlights.is_empty() {
            "empty"
        } else {
            "done"
        };
        let _ = self.save_active_run(
            "fast",
            &opened.bvid,
            Some(&opened),
            Some(&finding),
            &report,
            state,
        );
        if let Ok(mut slot) = self.active_report.lock() {
            *slot = Some(report);
        }
        self.active_found.store(1, Ordering::SeqCst);
        self.active_running.store(false, Ordering::SeqCst);
        self.set_active_current(None);
        self.active_set_note(if state == "empty" {
            "材料不足，已保存空时间列表"
        } else {
            "快速分析完成"
        });
        self.publish();
    }

    fn active_video_loop(&self, config: EngineConfig, session: Arc<Session>, bvid: String) {
        let system = ACTIVE_AGENT_SYSTEM_PROMPT.to_string();
        let user = format!(
            "## 用户请求\n分析这个视频（{bvid}）。\n\
             按讲解逻辑单元拆分，每段给时间范围、核心内容、0-10 分和理由；\
             时间段可以不连续，跳过寒暄、广告、重复和空镜。\
             材料不足时不要编造时间点，units 返回空数组；完成后必须调用 submit_report。\n\
             建议先调用 open_video 打开视频，再根据看到的材料自己决定用哪些工具。\n"
        );
        self.set_active_current(Some((bvid.clone(), String::new())));
        self.active_set_note("Agent 准备中…");
        self.active_trace_note("Agent 准备中…");
        self.active_trace_user_prompt(&user);
        self.publish();

        let work_dir = std::env::temp_dir().join("biibiagent-fish-active");
        let _ = std::fs::remove_dir_all(&work_dir);
        if let Err(error) = std::fs::create_dir_all(&work_dir) {
            let reason = format!("创建 Agent 工作目录失败：{error}");
            self.active_trace_mark("error", reason.clone());
            self.finish_active_video_error("agent", &bvid, &reason);
            return;
        }
        let mut state = AgentRunState {
            opened: None,
            movie: None,
            movie_bvid: String::new(),
            work_dir,
            clip_count: 0,
            clips: Vec::new(),
            network_bytes: 0,
            system_prompt: system.clone(),
            user_prompt: user.clone(),
            total_in: 0,
            total_out: 0,
            rate: None,
            no_candidates: false,
            // In watch mode open_video also fetches hot comments; the agent can
            // still ask for more with the comments tool.
            chat: false,
        };
        let mut messages: Vec<serde_json::Value> = vec![
            serde_json::json!({ "role": "system", "content": system }),
            serde_json::json!({ "role": "user", "content": user }),
        ];
        let tools = agent_tools::active_tool_definitions();
        let gateway_session = opencode_session("active");
        let max_turns = 16usize;
        let mut finding: Option<ActiveFinding> = None;
        let mut peak_count = 0usize;
        let mut danmaku_windows = 0usize;
        let mut submitted = false;

        for turn in 0..max_turns {
            if self.active_cancel.load(Ordering::SeqCst) {
                self.active_trace_mark("cancelled", "已停止");
                self.active_running.store(false, Ordering::SeqCst);
                self.set_active_current(None);
                self.active_set_note("已停止");
                self.publish();
                return;
            }
            let note = format!("Agent 第 {} 轮思考…", turn + 1);
            self.active_set_note(note.clone());
            self.active_trace_note(note);
            self.publish();

            let think_id = self.active_trace_think_running(
                &config.model,
                &format!("第 {} 轮 · 选择工具", turn + 1),
            );
            let ask_started = Instant::now();
            let asked = match runtime().block_on(self.ask_agent_with_retry(
                &config,
                &messages,
                &tools,
                &gateway_session,
                None,
            )) {
                Ok(asked) => asked,
                Err(error) => {
                    let reason = clip(&format!("{error:#}"), 240);
                    let ask_ms = ask_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    self.active_trace_think_done(
                        &think_id,
                        "failed",
                        reason.clone(),
                        String::new(),
                        ask_ms,
                        0,
                    );
                    self.active_trace_tool(
                        "analysis",
                        "模型分析",
                        "failed",
                        reason.clone(),
                        serde_json::json!({ "bvid": bvid }),
                        serde_json::json!({ "error": reason }),
                        ask_ms,
                        0,
                    );
                    self.active_trace_mark("error", format!("模型失败：{reason}"));
                    self.finish_active_video_error(
                        "agent",
                        &bvid,
                        &format!("模型调用失败：{reason}"),
                    );
                    return;
                }
            };
            if self.active_cancel.load(Ordering::SeqCst) {
                self.active_trace_mark("cancelled", "已停止");
                self.active_running.store(false, Ordering::SeqCst);
                self.set_active_current(None);
                self.active_set_note("已停止");
                self.publish();
                return;
            }
            let ask_ms = ask_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            self.active_usage_add_agent(&asked);
            let tokens = asked.tokens_in.saturating_add(asked.tokens_out);
            let thought = match (asked.reasoning.trim(), asked.content.trim()) {
                ("", "") => String::new(),
                (reasoning, "") => reasoning.to_string(),
                ("", content) => content.to_string(),
                (reasoning, content) => format!("{reasoning}\n\n{content}"),
            };
            let call_names = asked
                .tool_calls
                .iter()
                .map(|call| call.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let detail = if call_names.is_empty() {
                let preview = clip(&collapse_ws(&thought), 180);
                if preview.is_empty() {
                    "没有工具调用".to_string()
                } else {
                    preview
                }
            } else {
                format!("第 {} 轮 · 调用 {}", turn + 1, call_names)
            };
            self.active_trace_think_done(
                &think_id,
                "ok",
                detail,
                clip(&thought, 12_000),
                ask_ms,
                tokens,
            );

            let mut assistant = serde_json::json!({
                "role": "assistant",
                "content": asked.content,
            });
            if !asked.reasoning.trim().is_empty() {
                assistant["reasoning_content"] = serde_json::json!(asked.reasoning);
            }
            if !asked.tool_calls.is_empty() {
                assistant["tool_calls"] = serde_json::Value::Array(
                    asked
                        .tool_calls
                        .iter()
                        .map(|call| {
                            serde_json::json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                            })
                        })
                        .collect(),
                );
            }
            messages.push(assistant);

            if asked.tool_calls.is_empty() {
                // A plain-text turn is not the finish line. Accept a full JSON
                // object as a fallback, otherwise ask for the tool.
                let parsed = state
                    .opened
                    .as_ref()
                    .and_then(|opened| parse_active_finding(&asked.content, opened));
                if let Some(parsed) = parsed {
                    finding = Some(parsed);
                    break;
                }
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": "还没有提交报告。请继续用工具补齐证据，完成后调用 submit_report；不要用普通文本结束。"
                }));
                continue;
            }

            let mut image_messages: Vec<serde_json::Value> = Vec::new();
            for call in &asked.tool_calls {
                if self.active_cancel.load(Ordering::SeqCst) {
                    self.active_trace_mark("cancelled", "已停止");
                    self.active_running.store(false, Ordering::SeqCst);
                    self.set_active_current(None);
                    self.active_set_note("已停止");
                    self.publish();
                    return;
                }
                let args_value = serde_json::from_str::<serde_json::Value>(&call.arguments)
                    .unwrap_or_else(|_| serde_json::json!({ "raw": call.arguments }));
                if call.name == "submit_report" {
                    let parsed = state.opened.as_ref().and_then(|opened| {
                        let raw = serde_json::to_string(&args_value).unwrap_or_default();
                        parse_active_finding(&raw, opened)
                    });
                    match parsed {
                        Some(parsed) => {
                            self.active_trace_tool(
                                "submit_report",
                                "提交报告",
                                "ok",
                                format!("{} 段 · {:.1} 分", parsed.highlights.len(), parsed.score),
                                args_value.clone(),
                                args_value,
                                0,
                                0,
                            );
                            finding = Some(parsed);
                            submitted = true;
                            break;
                        }
                        None => {
                            let reason = if state.opened.is_none() {
                                "先调用 open_video 打开视频，再提交报告"
                            } else {
                                "submit_report 缺少 one_line 或 JSON 格式不正确"
                            };
                            self.active_trace_tool(
                                "submit_report",
                                "提交报告",
                                "failed",
                                reason,
                                args_value,
                                serde_json::json!({ "error": reason }),
                                0,
                                0,
                            );
                            messages.push(serde_json::json!({
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": serde_json::json!({ "error": reason }).to_string(),
                            }));
                            continue;
                        }
                    }
                }
                let label = agent_tools::tool_label(&call.name);
                let tool_started = Instant::now();
                let outcome = self.execute_agent_tool(&config, &session, &mut state, call, "");
                let tool_ms = tool_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                match outcome {
                    Ok(out) => {
                        state.network_bytes = state.network_bytes.saturating_add(out.bytes);
                        if call.name == "video_peaks" {
                            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&out.output)
                            {
                                let count = value
                                    .get("peaks")
                                    .and_then(|value| value.as_array())
                                    .map(|items| items.len())
                                    .unwrap_or(0);
                                peak_count = peak_count.max(count);
                            }
                        } else if call.name == "danmaku" {
                            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&out.output)
                            {
                                let count = value
                                    .get("count")
                                    .and_then(|value| value.as_u64())
                                    .unwrap_or(0);
                                if count > 0 {
                                    danmaku_windows += 1;
                                }
                            }
                        }
                        if call.name == "open_video" {
                            if let Some(opened) = state.opened.as_ref() {
                                self.set_active_current(Some((
                                    opened.bvid.clone(),
                                    opened.title.clone(),
                                )));
                                if let Ok(mut guard) = self.active_trace.lock() {
                                    if let Some(view) = guard.as_mut() {
                                        view.set_video(
                                            &opened.bvid,
                                            &opened.title,
                                            &opened.up_name,
                                            &opened.cover,
                                            opened.duration_s,
                                        );
                                        view.note =
                                            format!("正在分析《{}》…", clip(&opened.title, 30));
                                        view.updated_at = now();
                                    }
                                }
                            }
                        }
                        let output_value = serde_json::from_str::<serde_json::Value>(&out.output)
                            .unwrap_or_else(|_| serde_json::json!({ "raw": out.output }));
                        self.active_trace_tool(
                            &call.name,
                            label,
                            "ok",
                            out.summary.clone(),
                            args_value,
                            output_value,
                            tool_ms,
                            0,
                        );
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": clip(&out.content, 20_000),
                        }));
                        if !out.images.is_empty() {
                            let mut parts = vec![serde_json::json!({
                                "type": "text",
                                "text": format!(
                                    "{} 的画面拼图（{} 张，按时间顺序，左上角是时间戳）。",
                                    label,
                                    out.images.len()
                                ),
                            })];
                            for image in &out.images {
                                if let Ok(data) = self.agent_image_data_url(&image.key) {
                                    parts.push(serde_json::json!({
                                        "type": "image_url",
                                        "image_url": { "url": data, "detail": "high" }
                                    }));
                                }
                            }
                            image_messages
                                .push(serde_json::json!({ "role": "user", "content": parts }));
                        }
                    }
                    Err(error) => {
                        let mut message = format!("{error:#}");
                        if call.name == "watch_clip" && message.contains("403") {
                            message.push_str(
                                "\n\n提示：这个视频的 CDN 拒绝抽帧（403）。不要重复调用 watch_clip；改用字幕、评论、弹幕，或直接 submit_report 说明材料不足。",
                            );
                        }
                        self.active_trace_tool(
                            &call.name,
                            label,
                            "failed",
                            clip(&message, 240),
                            args_value,
                            serde_json::json!({ "error": message }),
                            tool_ms,
                            0,
                        );
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": serde_json::json!({ "error": message }).to_string(),
                        }));
                    }
                }
            }
            messages.extend(image_messages);
            compact_image_messages(&mut messages);
            if submitted {
                break;
            }
        }

        let Some(mut finding) = finding else {
            let reason = format!("Agent 没有在 {max_turns} 轮内提交报告");
            self.active_trace_tool(
                "analysis",
                "模型分析",
                "failed",
                reason.clone(),
                serde_json::json!({ "bvid": bvid }),
                serde_json::json!({ "error": reason }),
                0,
                0,
            );
            self.active_trace_mark("error", reason.clone());
            self.finish_active_video_error("agent", &bvid, &reason);
            return;
        };
        let Some(opened) = state.opened.as_ref() else {
            let reason = "Agent 没有打开视频";
            self.active_trace_mark("error", reason);
            self.finish_active_video_error("agent", &bvid, reason);
            return;
        };
        let effective_peak_count = peak_count.max(danmaku_windows);
        let clip_count = state.clips.len();
        if !material_has_time_anchor(opened, effective_peak_count, clip_count) {
            finding.highlights.clear();
            finding.best_segment.clear();
            finding.time_cost_min = 0;
        }
        self.active_trace_finding(&finding);
        let report = format_video_report(
            &opened.bvid,
            opened,
            &finding,
            effective_peak_count,
            clip_count,
        );
        let state = if finding.highlights.is_empty() {
            "empty"
        } else {
            "done"
        };
        let _ = self.save_active_run(
            "agent",
            &opened.bvid,
            Some(opened),
            Some(&finding),
            &report,
            state,
        );
        if let Ok(mut slot) = self.active_report.lock() {
            *slot = Some(report);
        }
        self.active_found.store(1, Ordering::SeqCst);
        self.active_running.store(false, Ordering::SeqCst);
        self.set_active_current(None);
        self.active_set_note(if state == "empty" {
            "材料不足，已保存空时间列表"
        } else {
            "进阶分析完成"
        });
        self.publish();
    }

    fn finish_active_video_error(&self, mode: &str, bvid: &str, reason: &str) {
        let report = format!(
            "# {} · 分析失败\n\n- 错误：{}\n",
            bvid.trim(),
            reason.trim()
        );
        let _ = self.save_active_run(mode, bvid, None, None, &report, "error");
        if let Ok(mut slot) = self.active_report.lock() {
            *slot = Some(report);
        }
        self.active_running.store(false, Ordering::SeqCst);
        self.set_active_current(None);
        self.active_set_note(format!("分析失败：{}", clip(reason, 60)));
        self.publish();
    }

    fn active_usage_snapshot(&self) -> ActiveUsage {
        self.active_usage
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Format the one-shot 热门分析 report. The per-video JSON is already
    /// structured; this only lays it out, so no second model call is needed.
    fn ranking_report(
        &self,
        label: &str,
        total: usize,
        model: &str,
        usage: &ActiveUsage,
        entries: &[RankingEntry],
        failures: &[(usize, String)],
        stopped: bool,
    ) -> String {
        let mut out = String::new();
        let framed = |title: &str| -> String {
            let title = title.trim();
            if title.is_empty() {
                "未命名视频".to_string()
            } else if title.starts_with('《') {
                title.to_string()
            } else {
                format!("《{title}》")
            }
        };
        let (year, month, day) = civil_from_day((now() + local_offset()).div_euclid(86_400));
        out.push_str(&format!("# {label} · 前 {total} 个视频分析\n\n"));
        out.push_str(&format!("- 生成：{year:04}-{month:02}-{day:02}\n"));
        out.push_str(&format!("- 模型：{model}\n"));
        out.push_str(&format!(
            "- 用量：输入 {} · 输出 {} · 缓存 {} tokens · 约 ¥{:.2}\n",
            usage.tokens_in, usage.tokens_out, usage.tokens_cached, usage.cost_cny
        ));
        if stopped {
            out.push_str("- 状态：已手动停止，以下为已完成部分\n");
        }
        out.push_str("\n## 总览\n");
        if entries.is_empty() {
            out.push_str("暂无完成的视频。\n");
        }
        for entry in entries {
            out.push_str(&format!(
                "{}. {} · {:.1}/10 · {}\n",
                entry.rank,
                framed(&entry.finding.title),
                entry.finding.score,
                entry.finding.one_line
            ));
        }
        out.push('\n');
        for entry in entries {
            let finding = &entry.finding;
            let view = entry.view;
            let view_text = if view >= 100_000_000 {
                format!("{:.1}亿", view as f64 / 100_000_000.0)
            } else if view >= 10_000 {
                format!("{:.1}万", view as f64 / 10_000.0)
            } else {
                view.to_string()
            };
            out.push_str(&format!("## {} · {}\n", entry.rank, framed(&finding.title)));
            out.push_str(&format!(
                "- UP：{} · 时长：{} · 播放：{}\n",
                finding.up_name,
                mmss(entry.duration_s),
                view_text
            ));
            out.push_str(&format!(
                "- 结论：{}（{:.1}/10 · {}）\n",
                finding.one_line, finding.score, finding.verdict
            ));
            if !finding.why_you.trim().is_empty() {
                out.push_str(&format!("- 适合：{}\n", finding.why_you.trim()));
            }
            if !finding.highlights.is_empty() {
                out.push_str("- 哪里好看：\n");
                for highlight in &finding.highlights {
                    let at = if highlight.at.trim().is_empty() {
                        String::new()
                    } else {
                        format!("{} · ", highlight.at.trim())
                    };
                    out.push_str(&format!(
                        "  - {}{} —— {}\n",
                        at, highlight.title, highlight.why
                    ));
                }
            }
            if !finding.best_segment.trim().is_empty() {
                out.push_str(&format!("- 最佳片段：{}\n", finding.best_segment.trim()));
            }
            if !finding.tags.is_empty() {
                out.push_str(&format!("- 标签：{}\n", finding.tags.join(" / ")));
            }
            if !finding.risks.is_empty() {
                out.push_str(&format!("- 风险：{}\n", finding.risks.join("；")));
            }
            out.push('\n');
        }
        if !failures.is_empty() {
            out.push_str("## 未完成\n");
            for (rank, reason) in failures {
                out.push_str(&format!("- 第 {rank} 个：{reason}\n"));
            }
        }
        out
    }

    /// Top danmaku bursts across the whole video: prompt-ready text plus the
    /// structured rows the trace panel shows. These give the patrol audience
    /// evidence the uploader's own metadata cannot.
    fn active_danmaku_peaks(
        &self,
        session: &Session,
        opened: &OpenedVideo,
    ) -> (String, Vec<serde_json::Value>) {
        if opened.cid == 0 || opened.duration_s == 0 {
            return (String::new(), Vec::new());
        }
        let rows = runtime().block_on(session.danmaku_range(
            opened.cid,
            0,
            opened.duration_s,
        ));
        if rows.is_empty() {
            return (String::new(), Vec::new());
        }
        let window_s = 30u64;
        let mut buckets: HashMap<u64, (usize, Vec<String>)> = HashMap::new();
        for item in rows {
            let bucket = (item.progress_ms as u64 / 1000) / window_s;
            let entry = buckets.entry(bucket).or_insert((0, Vec::new()));
            entry.0 += 1;
            if entry.1.len() < 4 {
                let text = clip(item.text.trim(), 60);
                if !text.is_empty() && !entry.1.iter().any(|existing| existing == &text) {
                    entry.1.push(text);
                }
            }
        }
        let mut peaks: Vec<(u64, usize, Vec<String>)> = buckets
            .into_iter()
            .map(|(bucket, (count, samples))| (bucket, count, samples))
            .collect();
        peaks.sort_by(|a, b| b.1.cmp(&a.1));
        let peaks: Vec<_> = peaks.into_iter().take(6).collect();
        let text = peaks
            .iter()
            .map(|(bucket, count, samples)| {
                let start = bucket * window_s;
                format!(
                    "- {}–{}（{} 条）：{}\n",
                    mmss(start),
                    mmss((start + window_s).min(opened.duration_s)),
                    count,
                    samples.join("；")
                )
            })
            .collect();
        let items = peaks
            .iter()
            .map(|(bucket, count, samples)| {
                let start = bucket * window_s;
                serde_json::json!({
                    "at": format!("{}–{}", mmss(start), mmss((start + window_s).min(opened.duration_s))),
                    "start_s": start,
                    "danmaku_count": count,
                    "samples": samples,
                })
            })
            .collect();
        (text, items)
    }

    fn active_sleep(&self, secs: u64) -> bool {
        for _ in 0..secs.saturating_mul(10) {
            if self.active_cancel.load(Ordering::SeqCst) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        true
    }

    fn active_set_note(&self, note: impl Into<String>) {
        if let Ok(mut slot) = self.active_note.lock() {
            *slot = note.into();
        }
        self.publish();
    }

    fn set_active_current(&self, value: Option<(String, String)>) {
        if let Ok(mut slot) = self.active_current.lock() {
            *slot = value;
        }
    }

    /// Start a fresh transcript for the next candidate, keeping the run's
    /// system prompt and model. Candidate rows are part of the transcript so
    /// the panel shows what the patrol chose from before it opened anything.
    fn active_trace_begin_video(
        &self,
        video: &Candidate,
        candidates: &[Candidate],
        candidates_ms: u64,
    ) {
        if let Ok(mut guard) = self.active_trace.lock() {
            let Some(view) = guard.as_mut() else {
                return;
            };
            view.state = "running".to_string();
            view.steps.clear();
            view.reply = None;
            view.user_prompt.clear();
            view.note = format!("正在看《{}》…", clip(&video.title, 30));
            view.set_video(
                &video.bvid,
                &video.title,
                &video.up_name,
                "",
                video.duration_s,
            );
            view.updated_at = now();
        }
        let items: Vec<serde_json::Value> = candidates
            .iter()
            .take(20)
            .map(|item| {
                serde_json::json!({
                    "bvid": item.bvid,
                    "title": clip(&item.title, 120),
                    "up_name": item.up_name,
                    "duration_s": item.duration_s,
                    "view": item.view,
                })
            })
            .collect();
        self.active_trace_tool(
            "list_videos",
            "推荐视频",
            "ok",
            format!("首页推荐 · {} 条候选", items.len()),
            serde_json::json!({ "source": "home", "limit": 12 }),
            serde_json::json!({
                "label": "首页推荐",
                "count": items.len(),
                "videos": items,
            }),
            candidates_ms,
            0,
        );
    }

    /// Append one tool row to the patrol transcript.
    #[allow(clippy::too_many_arguments)]
    fn active_trace_tool(
        &self,
        tool: &str,
        title: &str,
        state: &str,
        detail: impl Into<String>,
        arguments: serde_json::Value,
        output: serde_json::Value,
        ms: u64,
        tokens: u64,
    ) {
        let Ok(mut guard) = self.active_trace.lock() else {
            return;
        };
        let Some(view) = guard.as_mut() else {
            return;
        };
        let id = view.next_step_id(tool);
        view.push_step(AgentStepView {
            id,
            kind: "tool".to_string(),
            title: title.to_string(),
            meta: match state {
                "ok" => "完成".to_string(),
                "skipped" => "跳过".to_string(),
                "failed" => "失败".to_string(),
                _ => "运行中".to_string(),
            },
            state: state.to_string(),
            detail: detail.into(),
            arguments: serde_json::to_string_pretty(&arguments).unwrap_or_default(),
            output: serde_json::to_string_pretty(&output).unwrap_or_default(),
            tool: tool.to_string(),
            ms,
            tokens,
            ..AgentStepView::default()
        });
    }

    /// Push the model row before the call so the panel can show it running;
    /// [`Self::active_trace_think_done`] fills in tokens and duration.
    fn active_trace_think_running(&self, model: &str, detail: &str) -> String {
        let Ok(mut guard) = self.active_trace.lock() else {
            return String::new();
        };
        let Some(view) = guard.as_mut() else {
            return String::new();
        };
        let id = view.next_step_id("think");
        view.push_step(AgentStepView {
            id: id.clone(),
            kind: "thinking".to_string(),
            title: "模型判断".to_string(),
            meta: model.to_string(),
            state: "running".to_string(),
            detail: detail.to_string(),
            tool: "deepseek".to_string(),
            ..AgentStepView::default()
        });
        id
    }

    fn active_trace_think_done(
        &self,
        id: &str,
        state: &str,
        detail: impl Into<String>,
        thinking: impl Into<String>,
        ms: u64,
        tokens: u64,
    ) {
        let Ok(mut guard) = self.active_trace.lock() else {
            return;
        };
        let Some(view) = guard.as_mut() else {
            return;
        };
        if let Some(step) = view.steps.iter_mut().find(|step| step.id == id) {
            step.state = state.to_string();
            step.meta = view.model.clone();
            step.detail = detail.into();
            step.thinking = thinking.into();
            step.ms = ms;
            step.tokens = tokens;
        }
        view.updated_at = now();
    }

    fn active_trace_note(&self, note: impl Into<String>) {
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.note = note.into();
                view.updated_at = now();
            }
        }
    }

    fn active_trace_user_prompt(&self, text: &str) {
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.user_prompt = text.to_string();
                view.updated_at = now();
            }
        }
    }

    /// Close the current transcript with the parsed finding as a chat reply.
    fn active_trace_finding(&self, finding: &ActiveFinding) {
        let mut reply = format!("**{}**\n\n{}", finding.verdict, finding.one_line);
        if !finding.dimensions.is_empty() {
            let dimensions = finding
                .dimensions
                .iter()
                .map(|dimension| {
                    format!("{} {:.1}/10", dimension.name.trim(), dimension.score)
                })
                .collect::<Vec<_>>()
                .join(" · ");
            reply.push_str(&format!("\n\n维度：{dimensions}"));
        }
        if !finding.why_you.trim().is_empty() {
            reply.push_str("\n\n");
            reply.push_str(finding.why_you.trim());
        }
        let has_units = finding
            .highlights
            .iter()
            .any(|point| !point.summary.trim().is_empty() || point.score > 0.0);
        if has_units {
            reply.push_str("\n\n**分段**\n");
            for point in &finding.highlights {
                let at = if point.at.trim().is_empty() {
                    String::new()
                } else {
                    format!("`{}` ", point.at.trim())
                };
                let score = if point.score > 0.0 {
                    format!(" · {:.1}/10 {}", point.score, worth_label(point.score))
                } else {
                    String::new()
                };
                reply.push_str(&format!("- {at}**{}**{score}\n", point.title.trim()));
                if !point.summary.trim().is_empty() {
                    reply.push_str(&format!("  {}\n", point.summary.trim()));
                }
                if !point.why.trim().is_empty() && point.why.trim() != point.summary.trim() {
                    reply.push_str(&format!("  理由：{}\n", point.why.trim()));
                }
            }
        } else if !finding.highlights.is_empty() {
            reply.push_str("\n\n**重点**\n");
            for point in &finding.highlights {
                let at = if point.at.trim().is_empty() {
                    String::new()
                } else {
                    format!("`{}` ", point.at.trim())
                };
                reply.push_str(&format!(
                    "- {at}**{}**：{}\n",
                    point.title.trim(),
                    point.why.trim()
                ));
            }
        }
        if !has_units && !finding.best_segment.trim().is_empty() {
            reply.push_str(&format!(
                "\n建议片段：`{}`",
                finding.best_segment.trim()
            ));
        }
        if !finding.risks.is_empty() {
            reply.push_str("\n\n**风险**\n");
            for risk in &finding.risks {
                reply.push_str(&format!("- {}\n", risk.trim()));
            }
        }
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.state = "done".to_string();
                view.note = finding.one_line.clone();
                view.reply = Some(AgentReplyView {
                    score: finding.score,
                    verdict: finding.verdict.clone(),
                    one_line: finding.one_line.clone(),
                    reasons: finding
                        .highlights
                        .iter()
                        .map(|point| point.title.clone())
                        .collect(),
                    tags: finding.tags.clone(),
                    quote: finding.why_you.clone(),
                    ..AgentReplyView::default()
                });
                let id = view.next_step_id("reply");
                view.push_step(AgentStepView {
                    id,
                    kind: "assistant".to_string(),
                    title: "判断".to_string(),
                    meta: format!("{:.1} 分", finding.score),
                    state: "ok".to_string(),
                    detail: finding.one_line.clone(),
                    thinking: reply,
                    tool: "deepseek".to_string(),
                    tokens: 0,
                    ..AgentStepView::default()
                });
                view.updated_at = now();
            }
        }
    }

    fn active_trace_mark(&self, state: &str, note: impl Into<String>) {
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.state = state.to_string();
                view.note = note.into();
                view.updated_at = now();
            }
        }
    }

    /// Add one model call to the run totals.
    fn active_usage_add(&self, asked: &Asked) {
        self.active_usage_add_parts(
            asked.tokens_in,
            asked.tokens_out,
            asked.tokens_cached,
            asked.cost_cny,
        );
    }

    /// Add one tool-calling model turn to the run totals.
    fn active_usage_add_agent(&self, asked: &AgentAsk) {
        self.active_usage_add_parts(
            asked.tokens_in,
            asked.tokens_out,
            asked.tokens_cached,
            asked.cost_cny,
        );
    }

    fn active_usage_add_parts(
        &self,
        tokens_in: u64,
        tokens_out: u64,
        tokens_cached: u64,
        cost_cny: f64,
    ) {
        let usage = {
            let Ok(mut guard) = self.active_usage.lock() else {
                return;
            };
            guard.tokens_in = guard.tokens_in.saturating_add(tokens_in);
            guard.tokens_out = guard.tokens_out.saturating_add(tokens_out);
            guard.tokens_cached = guard.tokens_cached.saturating_add(tokens_cached);
            guard.cost_cny += cost_cny;
            guard.clone()
        };
        if let Ok(mut guard) = self.active_trace.lock() {
            if let Some(view) = guard.as_mut() {
                view.tokens_in = usage.tokens_in;
                view.tokens_out = usage.tokens_out;
                view.tokens_cached = usage.tokens_cached;
                view.cost_cny = usage.cost_cny;
                view.updated_at = now();
            }
        }
        self.publish();
    }

    /// Persist one 主动 run so the history panel can reload its report and
    /// transcript later.
    fn save_active_run(
        &self,
        mode: &str,
        bvid: &str,
        opened: Option<&OpenedVideo>,
        finding: Option<&ActiveFinding>,
        report: &str,
        state: &str,
    ) -> Result<i64> {
        let trace = self.active_trace.lock().ok().and_then(|guard| guard.clone());
        let trace_json = serde_json::to_string(&trace.unwrap_or_default())
            .unwrap_or_else(|_| "{}".to_string());
        let usage = self.active_usage_snapshot();
        let title = opened.map(|value| value.title.clone()).unwrap_or_default();
        let up_name = opened.map(|value| value.up_name.clone()).unwrap_or_default();
        let cover = opened.map(|value| value.cover.clone()).unwrap_or_default();
        let score = finding.map(|value| value.score).unwrap_or(0.0);
        let verdict = finding.map(|value| value.verdict.clone()).unwrap_or_default();
        let one_line = finding.map(|value| value.one_line.clone()).unwrap_or_default();
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO active_runs (mode, bvid, title, up_name, cover, score, verdict, \
             one_line, report, trace_json, state, tokens_in, tokens_out, cost_cny, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                mode,
                bvid,
                title,
                up_name,
                cover,
                score,
                verdict,
                one_line,
                report,
                trace_json,
                state,
                usage.tokens_in as i64,
                usage.tokens_out as i64,
                usage.cost_cny,
                now(),
            ],
        )?;
        Ok(db.last_insert_rowid())
    }

    /// Newest first; the trace/report payload is loaded separately.
    pub fn active_history(&self, limit: usize) -> Result<Vec<ActiveRunSummary>> {
        let db = self.lock_db()?;
        let mut stmt = db.prepare(
            "SELECT id, mode, bvid, title, up_name, cover, score, verdict, one_line, \
             state, created_at FROM active_runs ORDER BY created_at DESC, id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit.clamp(1, 1000) as i64], |row| {
            Ok(ActiveRunSummary {
                id: row.get(0)?,
                mode: row.get(1)?,
                bvid: row.get(2)?,
                title: row.get(3)?,
                up_name: row.get(4)?,
                cover: row.get(5)?,
                score: row.get(6)?,
                verdict: row.get(7)?,
                one_line: row.get(8)?,
                state: row.get(9)?,
                created_at: row.get(10)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Restore one persisted run into the live 主动 snapshot.
    pub fn active_history_load(&self, id: i64) -> Result<Option<serde_json::Value>> {
        let row = {
            let db = self.lock_db()?;
            db.query_row(
                "SELECT mode, bvid, title, report, trace_json FROM active_runs WHERE id = ?1",
                params![id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                    ))
                },
            )
            .optional()?
        };
        let Some((mode, bvid, title, report, trace_json)) = row else {
            return Ok(None);
        };
        let trace: AgentView = serde_json::from_str(&trace_json).unwrap_or_default();
        if let Ok(mut slot) = self.active_report.lock() {
            *slot = Some(report);
        }
        if let Ok(mut slot) = self.active_trace.lock() {
            *slot = Some(trace.clone());
        }
        if let Ok(mut slot) = self.active_mode.lock() {
            *slot = mode;
        }
        if let Ok(mut slot) = self.active_current.lock() {
            *slot = Some((bvid, title));
        }
        if let Ok(mut slot) = self.active_usage.lock() {
            *slot = ActiveUsage {
                tokens_in: trace.tokens_in,
                tokens_out: trace.tokens_out,
                tokens_cached: trace.tokens_cached,
                cost_cny: trace.cost_cny,
            };
        }
        self.active_running.store(false, Ordering::SeqCst);
        self.active_set_note("已加载历史分析");
        self.publish();
        Ok(Some(serde_json::json!({ "snapshot": self.snapshot() })))
    }

    fn active_seen(&self, bvid: &str) -> bool {
        self.lock_db()
            .ok()
            .and_then(|db| {
                db.query_row(
                    "SELECT 1 FROM active_seen WHERE bvid = ?1",
                    params![bvid],
                    |_| Ok(()),
                )
                .optional()
                .ok()
                .flatten()
            })
            .is_some()
    }

    fn mark_active_seen(&self, bvid: &str) {
        if let Ok(db) = self.lock_db() {
            let _ = db.execute(
                "INSERT OR REPLACE INTO active_seen (bvid, at) VALUES (?1, ?2)",
                params![bvid, now()],
            );
        }
    }

    fn save_active_finding(&self, finding: &ActiveFinding) -> Result<()> {
        let highlights = serde_json::to_string(&finding.highlights)?;
        let risks = serde_json::to_string(&finding.risks)?;
        let tags = serde_json::to_string(&finding.tags)?;
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO active_findings (bvid, title, up_name, cover, score, verdict, \
             one_line, why_you, highlights_json, best_segment, time_cost_min, risks_json, \
             tags_json, confidence, created_at, status) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                finding.bvid,
                finding.title,
                finding.up_name,
                finding.cover,
                finding.score,
                finding.verdict,
                finding.one_line,
                finding.why_you,
                highlights,
                finding.best_segment,
                finding.time_cost_min as i64,
                risks,
                tags,
                finding.confidence,
                finding.created_at,
                finding.status,
            ],
        )?;
        Ok(())
    }

    /// True while a `fish-worker` thread exists (it may be paused).
    pub fn worker_alive(&self) -> bool {
        self.worker.load(Ordering::SeqCst)
    }

    fn spawn_with(&self, signals: Signals) {
        if let Ok(mut slot) = self.signals.lock() {
            *slot = Some(signals);
        }
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.stop_requested.store(false, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.cancel_current.store(false, Ordering::SeqCst);
        if self.worker.load(Ordering::SeqCst) {
            // The existing worker sees the new generation and exits at its next
            // safe point; its thread tail starts the new generation.
            self.restart.store(true, Ordering::SeqCst);
            return;
        }
        self.spawn_worker(generation);
    }

    /// Spawn one `fish-worker` for `generation`, or mark a restart request when
    /// another thread is still winding down.
    fn spawn_worker(&self, generation: u64) {
        if self
            .worker
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            self.restart.store(true, Ordering::SeqCst);
            return;
        }
        self.worker_generation.store(generation, Ordering::SeqCst);
        let Some(engine) = self.self_ref.lock().ok().and_then(|slot| slot.upgrade()) else {
            self.worker.store(false, Ordering::SeqCst);
            self.worker_generation.store(0, Ordering::SeqCst);
            return;
        };
        let spawned = std::thread::Builder::new()
            .name("fish-worker".to_string())
            .spawn(move || {
                engine.worker_loop(generation);
                engine.worker_generation.store(0, Ordering::SeqCst);
                engine.worker.store(false, Ordering::SeqCst);
                let wanted = engine.generation.load(Ordering::SeqCst);
                let restart = engine.restart.swap(false, Ordering::SeqCst);
                if restart && !engine.stop_requested.load(Ordering::SeqCst) && wanted != generation
                {
                    engine.spawn_worker(wanted);
                }
            });
        if spawned.is_err() {
            self.worker.store(false, Ordering::SeqCst);
            self.worker_generation.store(0, Ordering::SeqCst);
            self.set_state(FishState::Error("无法启动养鱼线程".to_string()));
        }
    }

    // -- worker ------------------------------------------------------------

    fn worker_loop(&self, generation: u64) {
        loop {
            if self.stop_requested.load(Ordering::SeqCst)
                || generation != self.generation.load(Ordering::SeqCst)
            {
                self.set_current(None);
                return;
            }
            if self.paused.load(Ordering::SeqCst) {
                self.set_state_if_current(generation, FishState::Paused);
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            let Ok(config) = self.config() else {
                self.set_state_if_current(
                    generation,
                    FishState::Error("养鱼配置不可用".to_string()),
                );
                return;
            };
            if config.key.trim().is_empty() {
                self.set_state_if_current(generation, FishState::NeedsKey);
                return;
            }
            self.set_state_if_current(generation, FishState::Running);
            let started = Instant::now();
            crate::player::tag_here("fish:agent");
            crate::player::note_fish_step(true);
            let outcome = self.run_agent_session(&config, generation, started);
            crate::player::note_fish_step(false);
            let stale = generation != self.generation.load(Ordering::SeqCst)
                || self.stop_requested.load(Ordering::SeqCst);
            let current = self.current.lock().ok().and_then(|guard| guard.clone());
            match outcome {
                Ok(Some(view)) => {
                    if stale {
                        return;
                    }
                    crate::debug_log(&format!(
                        "fish agent done bvid={} verdict={} score={:.1} ms={} tokens={}+{}",
                        view.bvid,
                        view.verdict,
                        view.score,
                        started.elapsed().as_millis(),
                        view.tokens_in,
                        view.tokens_out
                    ));
                    self.set_current(None);
                    self.finish_progress(
                        "done",
                        format!(
                            "完成 · {} · {:.1} 分 · 覆盖 {}%",
                            view.verdict,
                            view.score,
                            (view.evidence.coverage * 100.0).round() as u32
                        ),
                    );
                    self.publish();
                    // Single-step: stop here and keep the finished transcript
                    // on screen until 下一步 is clicked again.
                    if self.debug_steps.load(Ordering::SeqCst) {
                        self.set_state_if_current(generation, FishState::Idle);
                        self.publish();
                        return;
                    }
                }
                Ok(None) => {
                    // No candidate came back (offline feed / empty folder).
                    self.set_current(None);
                    self.set_state_if_current(generation, FishState::Waiting);
                    self.finish_progress("cancelled", "候选列表为空，等待补充");
                    self.publish();
                    if self.debug_steps.load(Ordering::SeqCst) {
                        self.set_state_if_current(generation, FishState::Idle);
                        self.publish();
                        return;
                    }
                }
                Err(_) if stale || self.cancel_current.load(Ordering::SeqCst) => {
                    if let Some((bvid, _)) = current.as_ref() {
                        self.requeue_bvid(bvid);
                    }
                    self.set_current(None);
                    self.finish_progress("cancelled", "已取消；当前视频已放回候选");
                    self.agent_with(|agent| {
                        agent.finish("cancelled", "已取消；当前视频已放回候选");
                    });
                    self.publish();
                    if stale {
                        return;
                    }
                }
                Err(err) => {
                    let message = format!("{err:#}");
                    if let Some((bvid, _)) = current.as_ref() {
                        self.fail_queue_bvid(bvid, &message);
                    }
                    self.set_current(None);
                    self.finish_progress("error", message.clone());
                    // Keep the failed turn and its error on screen. The next
                    // 下一步 starts a fresh attempt; nothing clears it first.
                    self.agent_fail(&message);
                    self.set_state_if_current(generation, FishState::Error(message));
                    self.publish();
                    return;
                }
            }
            if self.sleep_interval(config.interval_ms) {
                return;
            }
        }
    }

    /// The legacy queue worker, kept only for the deterministic mock-server
    /// Sleep between videos, waking early for pause/stop/generation changes.
    /// Returns true when the worker should exit.
    fn sleep_interval(&self, ms: u64) -> bool {
        let end = Instant::now() + Duration::from_millis(ms.max(1));
        loop {
            if self.stop_requested.load(Ordering::SeqCst) {
                return true;
            }
            if self.paused.load(Ordering::SeqCst) {
                return false;
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
    }

    /// Put a cancelled current row back to `pending` (attempts unchanged).
    fn requeue(&self, job: &Job) -> Result<()> {
        let db = self.lock_db()?;
        db.execute(
            "UPDATE queue SET state = 'pending', updated_at = ?2 \
             WHERE bvid = ?1 AND state = 'running'",
            params![job.bvid, now()],
        )?;
        crate::debug_log(&format!("fish requeue bvid={}", job.bvid));
        Ok(())
    }

    fn requeue_bvid(&self, bvid: &str) {
        if let Ok(db) = self.lock_db() {
            let _ = db.execute(
                "UPDATE queue SET state = 'pending', updated_at = ?2 \
                 WHERE bvid = ?1 AND state = 'running'",
                params![bvid, now()],
            );
        }
        crate::debug_log(&format!("fish agent requeue bvid={bvid}"));
    }

    fn fail_queue_bvid(&self, bvid: &str, message: &str) {
        if let Ok(db) = self.lock_db() {
            let _ = db.execute(
                "UPDATE queue SET state = 'error', attempts = attempts + 1, \
                 last_error = ?2, updated_at = ?3 WHERE bvid = ?1 AND state = 'running'",
                params![bvid, clip(message, 800), now()],
            );
        }
        crate::debug_log(&format!("fish agent queue error bvid={bvid}"));
    }

    /// Claim the highest-priority pending row (and mark it `running`).
    fn pop_next(&self) -> Option<Job> {
        for _ in 0..8 {
            let at = now();
            let db = self.db.lock().ok()?;
            let job = db
                .query_row(
                    "SELECT q.bvid, COALESCE(v.title, ''), q.attempts FROM queue q \
                     LEFT JOIN videos v ON v.bvid = q.bvid \
                     WHERE q.state = 'pending' \
                     ORDER BY q.priority DESC, q.updated_at ASC, q.bvid ASC LIMIT 1",
                    [],
                    |row| {
                        Ok(Job {
                            bvid: row.get(0)?,
                            title: row.get(1)?,
                            attempts: row.get(2)?,
                        })
                    },
                )
                .optional()
                .ok()??;
            let changed = db
                .execute(
                    "UPDATE queue SET state = 'running', updated_at = ?2 \
                     WHERE bvid = ?1 AND state = 'pending'",
                    params![job.bvid, at],
                )
                .ok()?;
            drop(db);
            if changed > 0 {
                return Some(job);
            }
        }
        None
    }

    /// Gather signals (through the watch plan) → ask DeepSeek → parse → store.
    fn process(
        &self,
        job: &Job,
        config: &EngineConfig,
        started: Instant,
        generation: u64,
    ) -> Result<VerdictView> {
        let base = self.materials_from_db(&job.bvid)?;
        self.begin_progress(&base.bvid, &base.title);
        self.begin_agent(&base, config);
        if self.stale_or_cancelled(generation) {
            return Err(anyhow!("已取消"));
        }
        let signals = self.signals.lock().ok().and_then(|slot| slot.clone());
        let (materials, mut evidence) = match signals {
            Some(Signals::Live(session)) => {
                let watch = config.watch_config(true);
                let mut ctx = WatchCtx::new(watch, meta_of(&base))
                    .with_session(session)
                    .with_gate(self.conclusion_gate.clone())
                    .with_cancel(self.cancel_current.clone());
                if let Some(hook) = self.watch_progress_hook() {
                    ctx = ctx.with_progress(hook);
                }
                if let Some(gate) = playback_gate() {
                    ctx = ctx.with_playback_gate(gate);
                }
                let run = WatchRun::new(ctx);
                let timeout = run.timeout();
                let outcome = runtime().block_on(async {
                    let execute = tokio::time::timeout(timeout, run.execute());
                    let cancel = wait_cancel(self.cancel_current.clone());
                    tokio::pin!(execute);
                    tokio::pin!(cancel);
                    match futures::future::select(execute, cancel).await {
                        futures::future::Either::Left((result, _)) => result.map_err(|err| {
                            if self.cancel_current.load(Ordering::SeqCst) {
                                anyhow!("已取消")
                            } else {
                                anyhow!("看片超时（{}s）：{err}", timeout.as_secs())
                            }
                        }),
                        futures::future::Either::Right((_, _)) => Err(anyhow!("已取消")),
                    }
                })?;
                if self.stale_or_cancelled(generation) {
                    return Err(anyhow!("已取消"));
                }
                let materials =
                    materials_from_gathered(&base, &outcome.gathered, &outcome.evidence);
                (materials, outcome.evidence)
            }
            None => return Err(anyhow!("养鱼引擎没有可用的 Bilibili 会话")),
        };

        if self.stale_or_cancelled(generation) {
            return Err(anyhow!("已取消"));
        }
        self.progress_note("材料已齐 · 正在请求 DeepSeek 判定…");
        let (system, user) = build_prompt(&materials, &config.instruction);
        let model = config.model.trim();
        let request = deepseek_request(model, &system, &user, 800);
        let request_json = clip(
            &serde_json::to_string_pretty(&request).unwrap_or_default(),
            24_000,
        );
        self.agent_begin_thinking(model, &system, &user, &request_json);
        let ask_started = Instant::now();
        let asked = runtime().block_on(async {
            let ask = self.ask(config, model, &system, &user, 800);
            let cancel = wait_cancel(self.cancel_current.clone());
            tokio::pin!(ask);
            tokio::pin!(cancel);
            match futures::future::select(ask, cancel).await {
                futures::future::Either::Left((result, _)) => result,
                futures::future::Either::Right((_, _)) => Err(anyhow!("已取消")),
            }
        })?;
        if self.stale_or_cancelled(generation) {
            return Err(anyhow!("已取消"));
        }
        let ask_ms = ask_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.agent_finish_thinking(
            ask_ms,
            asked.tokens_in,
            asked.tokens_out,
            asked.content.chars().count(),
            &asked.response,
        );
        let parsed = parse_verdict(&asked.content);
        if parsed.verdict == "也许" && parsed.reasons.is_empty() {
            crate::debug_log(&format!(
                "fish verdict parse fallback raw={}",
                clip(&collapse_ws(&asked.content), 400)
            ));
        }
        let total_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        // `cost_ms` already contains every watch step; only the verdict call's
        // own milliseconds are added, so the evidence line is not double-counted.
        let verdict_ms = total_ms.saturating_sub(evidence.cost_ms);
        evidence.append_verdict(verdict_ms, asked.tokens_in, asked.tokens_out);
        let view = VerdictView {
            bvid: materials.bvid.clone(),
            title: materials.title.clone(),
            up_name: materials.up_name.clone(),
            cover: materials.cover.clone(),
            score: parsed.score,
            verdict: parsed.verdict.clone(),
            one_line: parsed.one_line.clone(),
            reasons: parsed.reasons.clone(),
            tags: parsed.tags.clone(),
            quote: parsed.quote.clone(),
            at: now(),
            tokens_in: asked.tokens_in,
            tokens_out: asked.tokens_out,
            evidence: evidence.clone(),
        };
        if self.stale_or_cancelled(generation) {
            return Err(anyhow!("已取消"));
        }
        let hash = prompt_hash(model, &system, &user);
        self.store_success(
            job,
            &materials,
            &view,
            model,
            &hash,
            &evidence,
            started.elapsed(),
        )?;
        self.agent_finish_reply(AgentReplyView {
            score: view.score,
            verdict: view.verdict.clone(),
            one_line: view.one_line.clone(),
            reasons: view.reasons.clone(),
            tags: view.tags.clone(),
            quote: view.quote.clone(),
            ms: ask_ms,
            tokens_in: view.tokens_in,
            tokens_out: view.tokens_out,
        });
        Ok(view)
    }

    // -- continuous agent --------------------------------------------------

    fn begin_agent_waiting(&self, config: &EngineConfig) {
        let agent = AgentView::begin(&config.instruction, &config.model);
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(agent);
        }
        self.publish();
    }

    /// Best-effort throttled mirror of the live AgentView into chat_messages so
    /// streaming rows are visible to frontends polling SQLite.
    fn persist_live_agent(&self) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_millis() as u64)
            .unwrap_or(0);
        let last = self.live_sync_ms.load(Ordering::Relaxed);
        if last != 0 && now_ms.saturating_sub(last) < 80 {
            return;
        }
        if self
            .live_sync_ms
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let chat_id = self
            .live_chat_id
            .lock()
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .or_else(|| {
                self.chat
                    .lock()
                    .ok()
                    .and_then(|guard| guard.as_ref().map(|chat| chat.id.clone()))
            });
        let Some(chat_id) = chat_id else {
            return;
        };
        let Some(agent) = self
            .agent
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().cloned())
        else {
            return;
        };
        if let Ok(mut db) = self.db.lock() {
            let _ = sync_chat_messages_db(&mut db, &chat_id, &agent, now());
        }
    }

    fn agent_with<F>(&self, f: F)
    where
        F: FnOnce(&mut AgentView),
    {
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                f(agent);
            }
        }
        self.publish();
        if self.chat_busy.load(Ordering::SeqCst) {
            self.persist_live_agent();
        }
    }

    fn agent_next_id(&self, prefix: &str) -> String {
        loop {
            let seq = self.agent_step_seq.fetch_add(1, Ordering::SeqCst);
            let id = format!("{prefix}-{seq}");
            let exists = self
                .agent
                .lock()
                .ok()
                .and_then(|slot| {
                    slot.as_ref()
                        .map(|agent| agent.steps.iter().any(|row| row.id == id))
                })
                .unwrap_or(false);
            if !exists {
                return id;
            }
        }
    }

    fn agent_push(&self, step: AgentStepView) {
        self.agent_with(|agent| agent.push_step(step));
    }

    fn agent_update(&self, step: AgentStepView) {
        self.agent_with(|agent| agent.update_step(step));
    }

    fn agent_remove(&self, id: &str) {
        self.agent_with(|agent| agent.remove_step(id));
    }

    fn agent_set_video(&self, opened: &OpenedVideo) {
        self.agent_with(|agent| {
            agent.set_video(
                &opened.bvid,
                &opened.title,
                &opened.up_name,
                &opened.cover,
                opened.duration_s,
            );
        });
    }

    /// Keep a terminal failure visible in the transcript. The page is a
    /// single-step debug surface: an error must stay readable until the owner
    /// deliberately starts the next attempt, never be wiped by an automatic
    /// retry.
    fn agent_fail(&self, message: &str) {
        let note = if message.trim().is_empty() {
            "未知错误".to_string()
        } else {
            message.to_string()
        };
        self.agent_with(|agent| {
            agent.finish("error", &note);
            // `finish` already turns the running turn/tool row into a failed
            // row carrying this message. Only add a standalone error card when
            // there was no row that could show it (e.g. a setup failure).
            if agent
                .steps
                .iter()
                .any(|step| step.state == "failed" && step.detail == note)
            {
                return;
            }
            let id = format!("error-{}", agent.steps.len() + 1);
            agent.push_step(AgentStepView {
                id,
                kind: "error".to_string(),
                title: "运行出错".to_string(),
                state: "failed".to_string(),
                detail: note.clone(),
                thinking: note,
                ..AgentStepView::default()
            });
        });
    }

    fn agent_add_usage(&self, tokens_in: u64, tokens_cached: u64, tokens_out: u64, cost_cny: f64) {
        self.agent_with(|agent| {
            agent.tokens_in = agent.tokens_in.saturating_add(tokens_in);
            agent.tokens_cached = agent
                .tokens_cached
                .saturating_add(tokens_cached.min(tokens_in));
            agent.tokens_out = agent.tokens_out.saturating_add(tokens_out);
            agent.cost_tokens = agent
                .cost_tokens
                .saturating_add(tokens_in)
                .saturating_add(tokens_out);
            agent.cost_cny += cost_cny;
        });
    }

    /// The whole continuous loop for one video. `Ok(None)` means the candidate
    /// source was empty; the caller puts the worker into `Waiting` and retries.
    fn run_agent_session(
        &self,
        config: &EngineConfig,
        generation: u64,
        started: Instant,
    ) -> Result<Option<VerdictView>> {
        let Some(Signals::Live(session)) = self.signals.lock().ok().and_then(|slot| slot.clone())
        else {
            return Err(anyhow!("养鱼引擎没有可用的 Bilibili 会话"));
        };
        if let Some(previous) = self.agent_work_dir.lock().ok().and_then(|mut slot| slot.take()) {
            let _ = std::fs::remove_dir_all(previous);
        }
        self.clear_agent_images();
        self.set_current(None);
        self.clear_progress();
        self.begin_agent_waiting(config);
        self.begin_progress("", "");
        self.progress_note("正在挑选候选视频…");

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let work_dir = std::env::temp_dir()
            .join("biibiagent-fish-agent")
            .join(format!("run-{stamp}"));
        std::fs::create_dir_all(&work_dir)
            .with_context(|| format!("创建 Agent 工作目录失败：{}", work_dir.display()))?;
        if let Ok(mut slot) = self.agent_work_dir.lock() {
            *slot = Some(work_dir.clone());
        }

        let (system, user) = agent_initial_prompt(config);
        let mut state = AgentRunState {
            opened: None,
            movie: None,
            movie_bvid: String::new(),
            work_dir: work_dir.clone(),
            clip_count: 0,
            clips: Vec::new(),
            network_bytes: 0,
            system_prompt: system.clone(),
            user_prompt: user.clone(),
            total_in: 0,
            total_out: 0,
            rate: None,
            no_candidates: false,
            chat: false,
        };
        self.agent_with(|agent| {
            agent.system_prompt = system.clone();
            agent.user_prompt = user.clone();
        });

        let mut messages: Vec<serde_json::Value> = vec![
            serde_json::json!({ "role": "system", "content": system }),
            serde_json::json!({ "role": "user", "content": user }),
        ];
        let tools = agent_tools::tool_definitions();
        let gateway_session = opencode_session("watch");
        let max_turns = 10usize;

        for turn in 0..max_turns {
            if !self.wait_for_agent_step(generation) {
                return Err(anyhow!("已取消"));
            }
            if self.stale_or_cancelled(generation) {
                return Err(anyhow!("已取消"));
            }
            let request = agent_request(
                config,
                &messages_for_display(&messages),
                &tools,
                false,
            );
            let request_json = clip(&pretty_json(&request), 24_000);
            let think_id = self.agent_next_id("think");
            self.agent_push(AgentStepView {
                id: think_id.clone(),
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "running".to_string(),
                detail: format!("第 {} 轮 · 等待 DeepSeek…", turn + 1),
                arguments: request_json,
                tool: "deepseek".to_string(),
                ..AgentStepView::default()
            });
            self.progress_note(format!("Agent 第 {} 轮思考…", turn + 1));

            let ask_started = Instant::now();
            let asked = runtime().block_on(async {
                let ask = self.ask_agent_with_retry(config, &messages, &tools, &gateway_session, None);
                let cancel = wait_cancel(self.cancel_current.clone());
                tokio::pin!(ask);
                tokio::pin!(cancel);
                match futures::future::select(ask, cancel).await {
                    futures::future::Either::Left((result, _)) => result,
                    futures::future::Either::Right((_, _)) => Err(anyhow!("已取消")),
                }
            })?;
            if self.stale_or_cancelled(generation) {
                return Err(anyhow!("已取消"));
            }
            let ask_ms = ask_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            state.total_in = state.total_in.saturating_add(asked.tokens_in);
            state.total_out = state.total_out.saturating_add(asked.tokens_out);
            self.agent_add_usage(
                asked.tokens_in,
                asked.tokens_cached,
                asked.tokens_out,
                asked.cost_cny,
            );

            // Keep both the reasoning and the visible reply when the model
            // writes both; the transcript renders this as one readable turn.
            let thought = match (asked.reasoning.trim(), asked.content.trim()) {
                ("", "") => String::new(),
                (reasoning, "") => reasoning.to_string(),
                ("", content) => content.to_string(),
                (reasoning, content) => format!("{reasoning}\n\n{content}"),
            };
            let call_names = asked
                .tool_calls
                .iter()
                .map(|call| call.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let preview = if !thought.trim().is_empty() {
                clip(&collapse_ws(&thought), 180)
            } else if !call_names.is_empty() {
                format!("决定调用：{call_names}")
            } else {
                "没有文字，也没有工具调用".to_string()
            };
            self.agent_update(AgentStepView {
                id: think_id,
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "ok".to_string(),
                detail: preview,
                arguments: clip(&pretty_json(&request), 24_000),
                output: asked.response.clone(),
                tool: "deepseek".to_string(),
                thinking: clip(&thought, 12_000),
                ms: ask_ms,
                tokens: asked.tokens_in.saturating_add(asked.tokens_out),
                ..AgentStepView::default()
            });

            let mut assistant = serde_json::json!({
                "role": "assistant",
                "content": asked.content,
            });
            if !asked.reasoning.trim().is_empty() {
                assistant["reasoning_content"] = serde_json::json!(asked.reasoning);
            }
            if !asked.tool_calls.is_empty() {
                assistant["tool_calls"] = serde_json::Value::Array(
                    asked
                        .tool_calls
                        .iter()
                        .map(|call| {
                            serde_json::json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                            })
                        })
                        .collect(),
                );
            }
            messages.push(assistant);

            if asked.tool_calls.is_empty() {
                if state.rate.is_some() {
                    break;
                }
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": "请完成这个视频的最终评分和结论，并给出评分卡。只完成评分才算结束，不要用普通文本回答。"
                }));
                continue;
            }

            let mut image_messages: Vec<serde_json::Value> = Vec::new();
            for call in &asked.tool_calls {
                if self.stale_or_cancelled(generation) {
                        return Err(anyhow!("已取消"));
                }
                let tool_step_id = self.agent_next_id("tool");
                let label = agent_tools::tool_label(&call.name);
                let args_pretty = clip(
                    &pretty_json(
                        &serde_json::from_str::<serde_json::Value>(&call.arguments)
                            .unwrap_or_else(|_| serde_json::json!({ "raw": call.arguments })),
                    ),
                    12_000,
                );
                self.agent_push(AgentStepView {
                    id: tool_step_id.clone(),
                    kind: "tool".to_string(),
                    title: label.to_string(),
                    meta: call.name.clone(),
                    state: "running".to_string(),
                    detail: format!("调用 {}", call.name),
                    arguments: args_pretty.clone(),
                    tool: call.name.clone(),
                    ..AgentStepView::default()
                });
                let tool_started = Instant::now();
                let outcome =
                    self.execute_agent_tool_with_retry(config, &session, &mut state, call, &tool_step_id);
                let tool_ms = tool_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                match outcome {
                    Ok(out) => {
                        state.network_bytes = state.network_bytes.saturating_add(out.bytes);
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": clip(&out.content, 20_000),
                        }));
                        if !out.images.is_empty() {
                            let mut parts = vec![serde_json::json!({
                                "type": "text",
                                "text": format!(
                                    "{} 的画面拼图（{} 张，按时间顺序，左上角是时间戳）。请结合这一段的字幕和弹幕判断。",
                                    label,
                                    out.images.len()
                                ),
                            })];
                            for image in &out.images {
                                if let Ok(data) = self.agent_image_data_url(&image.key) {
                                    parts.push(serde_json::json!({
                                        "type": "image_url",
                                        "image_url": { "url": data, "detail": "high" }
                                    }));
                                }
                            }
                            image_messages.push(serde_json::json!({ "role": "user", "content": parts }));
                        }
                        self.agent_update(AgentStepView {
                            id: tool_step_id,
                            kind: "tool".to_string(),
                            title: label.to_string(),
                            meta: call.name.clone(),
                            state: "ok".to_string(),
                            detail: out.summary.clone(),
                            arguments: args_pretty,
                            output: clip(&out.output, 20_000),
                            tool: call.name.clone(),
                            images: out.images.clone(),
                            ms: tool_ms,
                            bytes: out.bytes,
                            ..AgentStepView::default()
                        });
                        if let Some(rate) = out.rate {
                            state.rate = Some(rate);
                        }
                    }
                    Err(err) => {
                        let message = format!("{err:#}");
                        let error_json = pretty_json(&serde_json::json!({ "error": message }));
                        self.agent_update(AgentStepView {
                            id: tool_step_id,
                            kind: "tool".to_string(),
                            title: label.to_string(),
                            meta: call.name.clone(),
                            state: "failed".to_string(),
                            detail: clip(&message, 240),
                            arguments: args_pretty,
                            output: clip(&error_json, 8_000),
                            tool: call.name.clone(),
                            ms: tool_ms,
                            ..AgentStepView::default()
                        });
                        messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": error_json,
                        }));
                    }
                }
                // Do not stop the batch early: every tool_call in the
                // assistant message must get its matching tool message before
                // the next request, even if rate_video already ran.
            }
            // DeepSeek requires every tool_call to be answered before the
            // next non-tool message. Queue image follow-ups until all tool
            // messages for this assistant turn are in place.
            messages.extend(image_messages);
            if state.rate.is_some() {
                break;
            }
        }

        if state.opened.is_none() && state.no_candidates && state.rate.is_none() {
            self.agent_with(|agent| {
                agent.finish("cancelled", "候选列表为空，等待补充");
            });
            return Ok(None);
        }

        if state.rate.is_none() {
            self.agent_with(|agent| {
                agent.finish(
                    "error",
                    &format!("Agent 在 {max_turns} 轮内没有调用 rate_video"),
                );
            });
            return Err(anyhow!("Agent 没有在 {max_turns} 轮内给出结论"));
        }

        let verdict = self.save_agent_verdict(config, &mut state, started)?;
        Ok(Some(verdict))
    }

    fn run_chat_turn(
        &self,
        config: &EngineConfig,
        generation: u64,
        mut chat: ChatSession,
        session: Arc<Session>,
    ) -> (ChatSession, Result<()>) {
        let result = self.chat_loop(config, generation, &mut chat, &session);
        (chat, result)
    }

    /// One user message, one model turn at a time until the model answers
    /// without asking for a tool. No mandatory `rate_video`, no automatic next
    /// video: the thread returns to the owner after each answer.
    fn chat_loop(
        &self,
        config: &EngineConfig,
        generation: u64,
        chat: &mut ChatSession,
        session: &Arc<Session>,
    ) -> Result<()> {
        let tools = agent_tools::chat_tool_definitions();
        // One user message may take as many model/tool rounds as it needs:
        // there is no tool-call round cap. Cancellation and the model's final
        // answer are the only exits.
        let mut turn = 0usize;
        loop {
            turn += 1;
            if self.stale_or_cancelled(generation) {
                bail!("已取消");
            }
            // Single-step chat: park before every model turn so the owner can
            // inspect the transcript and the tool results first. The first
            // click of Next runs the first request, later clicks continue the
            // loop after each tool batch.
            if !self.wait_for_agent_step(generation) {
                bail!("已取消");
            }
            self.progress_note(format!("Agent 第 {} 轮思考…", turn));
            let think_id = self.agent_next_id("think");
            self.agent_push(AgentStepView {
                id: think_id.clone(),
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "running".to_string(),
                detail: format!("第 {} 轮 · 等待 DeepSeek…", turn),
                tool: "deepseek".to_string(),
                ..AgentStepView::default()
            });
            let mut system_content = agent_tools::CHAT_SYSTEM_PROMPT.to_string();
            let taste = self.rec_taste_block();
            if !taste.is_empty() {
                system_content.push_str("\n\n");
                system_content.push_str(&taste);
            }
            let has_system = chat
                .messages
                .first()
                .and_then(|message| message.get("role"))
                .and_then(serde_json::Value::as_str)
                == Some("system");
            if has_system {
                if let Some(first) = chat.messages.first_mut() {
                    first["content"] = serde_json::Value::String(system_content.clone());
                }
            } else {
                chat.messages.insert(
                    0,
                    serde_json::json!({ "role": "system", "content": system_content.clone() }),
                );
            }
            chat.tools.system_prompt = system_content.clone();
            let view_prompt = system_content.clone();
            self.agent_with(|agent| {
                agent.system_prompt = view_prompt;
            });

            let ask_started = Instant::now();
            let mut reply_id: Option<String> = None;
            let mut live_reasoning = String::new();
            let mut live_content = String::new();
            let mut last_stream_flush = Instant::now();
            let mut on_delta = |reasoning_delta: &str, content_delta: &str| {
                if !reasoning_delta.is_empty() {
                    live_reasoning.push_str(reasoning_delta);
                }
                if !content_delta.is_empty() {
                    live_content.push_str(content_delta);
                    if reply_id.is_none() {
                        let id = self.agent_next_id("reply");
                        reply_id = Some(id.clone());
                        self.agent_push(AgentStepView {
                            id,
                            kind: "assistant".to_string(),
                            title: "Agent".to_string(),
                            state: "running".to_string(),
                            detail: clip(&collapse_ws(&live_content), 180),
                            thinking: clip(&live_content, 12_000),
                            tool: "assistant".to_string(),
                            ..AgentStepView::default()
                        });
                        last_stream_flush = Instant::now();
                        return;
                    }
                }
                if last_stream_flush.elapsed() < Duration::from_millis(60) {
                    return;
                }
                last_stream_flush = Instant::now();
                if !live_reasoning.is_empty() {
                    self.agent_update(AgentStepView {
                        id: think_id.clone(),
                        kind: "thinking".to_string(),
                        title: "思考".to_string(),
                        meta: config.model.clone(),
                        state: "running".to_string(),
                        detail: clip(&collapse_ws(&live_reasoning), 180),
                        thinking: clip(&live_reasoning, 12_000),
                        tool: "deepseek".to_string(),
                        ..AgentStepView::default()
                    });
                }
                if let Some(id) = reply_id.clone() {
                    self.agent_update(AgentStepView {
                        id,
                        kind: "assistant".to_string(),
                        title: "Agent".to_string(),
                        state: "running".to_string(),
                        detail: clip(&collapse_ws(&live_content), 180),
                        thinking: clip(&live_content, 12_000),
                        tool: "assistant".to_string(),
                        ..AgentStepView::default()
                    });
                }
            };
            let ask_result = {
                let mut sink = AskStream {
                    on_delta: &mut on_delta,
                };
                runtime().block_on(async {
                    let ask = self.ask_agent_with_retry(
                        config,
                        &chat.messages,
                        &tools,
                        &chat.session,
                        Some(&mut sink),
                    );
                    let cancel = wait_cancel(self.cancel_current.clone());
                    tokio::pin!(ask);
                    tokio::pin!(cancel);
                    match futures::future::select(ask, cancel).await {
                        futures::future::Either::Left((result, _)) => result,
                        futures::future::Either::Right((_, _)) => Err(anyhow!("已取消")),
                    }
                })
            };
            drop(on_delta);
            // Count every model call that actually consumed time, including
            // cancelled or failed requests, in both the persisted conversation
            // and the live usage header.
            let ask_ms = ask_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            chat.model_ms = chat.model_ms.saturating_add(ask_ms);
            self.agent_with(|agent| {
                agent.model_ms = agent.model_ms.saturating_add(ask_ms);
            });
            let asked = match ask_result {
                Ok(asked) => asked,
                Err(error) => {
                    let message = format!("{error:#}");
                    let row_state = if message.contains("已取消") {
                        "skipped"
                    } else {
                        "failed"
                    };
                    self.agent_update(AgentStepView {
                        id: think_id.clone(),
                        kind: "thinking".to_string(),
                        title: "思考".to_string(),
                        meta: config.model.clone(),
                        state: row_state.to_string(),
                        detail: clip(&message, 240),
                        thinking: clip(&live_reasoning, 12_000),
                        tool: "deepseek".to_string(),
                        ms: ask_ms,
                        ..AgentStepView::default()
                    });
                    if let Some(id) = reply_id.take() {
                        if live_content.trim().is_empty() {
                            self.agent_remove(&id);
                        } else {
                            self.agent_update(AgentStepView {
                                id,
                                kind: "assistant".to_string(),
                                title: "Agent".to_string(),
                                state: row_state.to_string(),
                                detail: clip(&collapse_ws(&live_content), 180),
                                thinking: clip(&live_content, 12_000),
                                tool: "assistant".to_string(),
                                ms: ask_ms,
                                ..AgentStepView::default()
                            });
                        }
                    }
                    return Err(error);
                }
            };
            if self.stale_or_cancelled(generation) {
                bail!("已取消");
            }
            chat.tools.total_in = chat.tools.total_in.saturating_add(asked.tokens_in);
            chat.tools.total_out = chat.tools.total_out.saturating_add(asked.tokens_out);
            chat.tokens_cached = chat.tokens_cached.saturating_add(asked.tokens_cached);
            chat.cost_cny += asked.cost_cny;
            self.agent_add_usage(
                asked.tokens_in,
                asked.tokens_cached,
                asked.tokens_out,
                asked.cost_cny,
            );

            let thought_preview = if !asked.reasoning.trim().is_empty() {
                clip(&collapse_ws(&asked.reasoning), 180)
            } else if !asked.tool_calls.is_empty() {
                format!(
                    "决定调用：{}",
                    asked
                        .tool_calls
                        .iter()
                        .map(|call| call.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else if !asked.content.trim().is_empty() {
                clip(&collapse_ws(&asked.content), 180)
            } else {
                "本轮没有返回思考文本".to_string()
            };
            self.agent_update(AgentStepView {
                id: think_id.clone(),
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "ok".to_string(),
                detail: thought_preview,
                thinking: clip(&asked.reasoning, 12_000),
                tool: "deepseek".to_string(),
                ms: ask_ms,
                tokens: asked.tokens_in.saturating_add(asked.tokens_out),
                ..AgentStepView::default()
            });

            let mut assistant = serde_json::json!({
                "role": "assistant",
                "content": asked.content,
            });
            if !asked.reasoning.trim().is_empty() {
                assistant["reasoning_content"] = serde_json::json!(asked.reasoning);
            }
            if !asked.tool_calls.is_empty() {
                assistant["tool_calls"] = serde_json::Value::Array(
                    asked
                        .tool_calls
                        .iter()
                        .map(|call| {
                            serde_json::json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                }
                            })
                        })
                        .collect(),
                );
            }
            chat.messages.push(assistant);
            // Contact sheets are large data URLs. The model has already seen
            // them in this turn; keep a short marker in history so a long
            // conversation does not resend every image on every message.
            compact_image_messages(&mut chat.messages);

            if !asked.content.trim().is_empty() {
                let had_placeholder = reply_id.is_some();
                let reply_step_id = reply_id
                    .take()
                    .unwrap_or_else(|| self.agent_next_id("reply"));
                let step = AgentStepView {
                    id: reply_step_id,
                    kind: "assistant".to_string(),
                    title: "Agent".to_string(),
                    state: "ok".to_string(),
                    detail: clip(&collapse_ws(&asked.content), 180),
                    thinking: clip(&asked.content, 12_000),
                    tool: "assistant".to_string(),
                    ms: ask_ms,
                    ..AgentStepView::default()
                };
                if had_placeholder {
                    self.agent_update(step);
                } else {
                    self.agent_push(step);
                }
            } else if let Some(id) = reply_id.take() {
                self.agent_remove(&id);
            }

            if asked.tool_calls.is_empty() {
                return Ok(());
            }

            if self.stale_or_cancelled(generation) {
                bail!("已取消");
            }
            struct ChatToolPrep {
                call: AgentToolCall,
                tool_step_id: String,
                tool_result_id: String,
                label: &'static str,
                args_pretty: String,
                work_dir: Option<PathBuf>,
            }
            let base_state = chat.tools.clone();
            let base_clips = base_state.clips.len();
            let mut preps: Vec<ChatToolPrep> = Vec::with_capacity(asked.tool_calls.len());
            // Publish every call/result pair first, then run the whole batch
            // concurrently. The blocks keep the model's order; results piece
            // in as each worker finishes.
            for (index, call) in asked.tool_calls.iter().enumerate() {
                let tool_step_id = self.agent_next_id("tool");
                let tool_result_id = self.agent_next_id("result");
                let label = agent_tools::tool_label(&call.name);
                let args_pretty = clip(
                    &pretty_json(
                        &serde_json::from_str::<serde_json::Value>(&call.arguments)
                            .unwrap_or_else(|_| serde_json::json!({ "raw": call.arguments })),
                    ),
                    12_000,
                );
                let args_preview = clip(&collapse_ws(&call.arguments), 180);
                self.agent_push(AgentStepView {
                    id: tool_step_id.clone(),
                    kind: "tool_call".to_string(),
                    title: label.to_string(),
                    meta: call.name.clone(),
                    state: "ok".to_string(),
                    detail: args_preview,
                    arguments: args_pretty.clone(),
                    tool: call.name.clone(),
                    ..AgentStepView::default()
                });
                self.agent_push(AgentStepView {
                    id: tool_result_id.clone(),
                    kind: "tool_result".to_string(),
                    title: label.to_string(),
                    meta: call.name.clone(),
                    state: "running".to_string(),
                    detail: "等待工具返回…".to_string(),
                    arguments: args_pretty.clone(),
                    tool: call.name.clone(),
                    ..AgentStepView::default()
                });
                // Parallel watch_clip calls each need their own movie/clip
                // directory so they cannot overwrite each other's sheets.
                let work_dir = if call.name == "watch_clip" {
                    let dir = chat
                        .tools
                        .work_dir
                        .join(format!("turn-{:02}-call-{:02}", turn, index + 1));
                    let _ = std::fs::create_dir_all(&dir);
                    Some(dir)
                } else {
                    None
                };
                preps.push(ChatToolPrep {
                    call: call.clone(),
                    tool_step_id,
                    tool_result_id,
                    label,
                    args_pretty,
                    work_dir,
                });
            }
            let total = preps.len();
            let (tx, rx) = std::sync::mpsc::channel::<(
                usize,
                AgentRunState,
                Result<AgentToolOutcome>,
                u64,
            )>();
            let mut completed: Vec<Option<(AgentRunState, Result<AgentToolOutcome>, u64)>> =
                (0..total).map(|_| None).collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(total);
                for (index, prep) in preps.iter().enumerate() {
                    let tx = tx.clone();
                    let call = prep.call.clone();
                    let step_id = prep.tool_step_id.clone();
                    let mut call_state = base_state.clone();
                    if let Some(dir) = &prep.work_dir {
                        call_state.work_dir = dir.clone();
                    }
                    let session = session.clone();
                    let engine = self;
                    handles.push(scope.spawn(move || {
                        let started = Instant::now();
                        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            engine.execute_agent_tool_with_retry(
                                config,
                                &session,
                                &mut call_state,
                                &call,
                                &step_id,
                            )
                        }));
                        let ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                        let outcome = match outcome {
                            Ok(outcome) => outcome,
                            Err(_) => Err(anyhow!("工具调用线程异常终止")),
                        };
                        let _ = tx.send((index, call_state, outcome, ms));
                    }));
                }
                drop(tx);
                for _ in 0..total {
                    let Ok((index, state, outcome, ms)) = rx.recv() else {
                        break;
                    };
                    match &outcome {
                        Ok(out) => {
                            self.agent_update(AgentStepView {
                                id: preps[index].tool_result_id.clone(),
                                kind: "tool_result".to_string(),
                                title: preps[index].label.to_string(),
                                meta: preps[index].call.name.clone(),
                                state: "ok".to_string(),
                                detail: out.summary.clone(),
                                arguments: preps[index].args_pretty.clone(),
                                output: clip(&out.output, 20_000),
                                tool: preps[index].call.name.clone(),
                                images: out.images.clone(),
                                ms,
                                bytes: out.bytes,
                                ..AgentStepView::default()
                            });
                        }
                        Err(error) => {
                            let message = format!("{error:#}");
                            let error_json = pretty_json(&serde_json::json!({ "error": message }));
                            self.agent_update(AgentStepView {
                                id: preps[index].tool_result_id.clone(),
                                kind: "tool_result".to_string(),
                                title: preps[index].label.to_string(),
                                meta: preps[index].call.name.clone(),
                                state: "failed".to_string(),
                                detail: clip(&message, 240),
                                arguments: preps[index].args_pretty.clone(),
                                output: clip(&error_json, 8_000),
                                tool: preps[index].call.name.clone(),
                                ms,
                                ..AgentStepView::default()
                            });
                        }
                    }
                    completed[index] = Some((state, outcome, ms));
                }
                for handle in handles {
                    let _ = handle.join();
                }
            });
            // Merge each call's state changes in the model's original call
            // order after all parallel tools finish, so later rounds see one
            // coherent open-video / clip / rate state.
            let base_opened_bvid = base_state
                .opened
                .as_ref()
                .map(|opened| opened.bvid.clone());
            let mut merged_clips = chat.tools.clips.clone();
            let mut merged_clip_count = chat.tools.clip_count;
            let mut merged_network = chat.tools.network_bytes;
            let mut tool_messages: Vec<serde_json::Value> = Vec::with_capacity(total);
            let mut image_messages: Vec<serde_json::Value> = Vec::new();
            for (index, prep) in preps.iter().enumerate() {
                let Some((state, outcome, _ms)) = completed[index].take() else {
                    continue;
                };
                let state_delta = state
                    .network_bytes
                    .saturating_sub(base_state.network_bytes);
                merged_network = merged_network.saturating_add(state_delta);
                match outcome {
                    Ok(out) => {
                        match prep.call.name.as_str() {
                            "open_video" => {
                                let switched = state
                                    .opened
                                    .as_ref()
                                    .map(|opened| opened.bvid.as_str())
                                    != base_opened_bvid.as_deref();
                                chat.tools.opened = state.opened.clone();
                                chat.tools.movie = state.movie.clone();
                                chat.tools.movie_bvid = state.movie_bvid.clone();
                                chat.tools.rate = state.rate.clone();
                                chat.tools.no_candidates = state.no_candidates;
                                if switched {
                                    merged_clips = state.clips.clone();
                                    merged_clip_count = state.clip_count;
                                }
                            }
                            "watch_clip" => {
                                if state.clips.len() > base_clips {
                                    let added = &state.clips[base_clips..];
                                    merged_clips.extend(added.iter().cloned());
                                    merged_clip_count =
                                        merged_clip_count.saturating_add(added.len());
                                }
                                if state.movie.is_some()
                                    && (base_state.movie.is_none()
                                        || state.movie_bvid != base_state.movie_bvid)
                                {
                                    chat.tools.movie = state.movie.clone();
                                    chat.tools.movie_bvid = state.movie_bvid.clone();
                                }
                            }
                            "rate_video" => {
                                chat.tools.rate = state.rate.clone();
                            }
                            "list_videos" => {
                                chat.tools.no_candidates = state.no_candidates;
                            }
                            _ => {}
                        }
                        merged_network = merged_network.saturating_add(out.bytes);
                        tool_messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": prep.call.id,
                            "content": clip(&out.content, 20_000),
                        }));
                        if !out.images.is_empty() {
                            let mut parts = vec![serde_json::json!({
                                "type": "text",
                                "text": format!(
                                    "{} 的画面拼图（{} 张，按时间顺序，左上角是时间戳）。",
                                    prep.label,
                                    out.images.len()
                                ),
                            })];
                            for image in &out.images {
                                if let Ok(data) = self.agent_image_data_url(&image.key) {
                                    parts.push(serde_json::json!({
                                        "type": "image_url",
                                        "image_url": { "url": data, "detail": "high" }
                                    }));
                                }
                            }
                            image_messages.push(serde_json::json!({ "role": "user", "content": parts }));
                        }
                    }
                    Err(error) => {
                        let message = format!("{error:#}");
                        let error_json = pretty_json(&serde_json::json!({ "error": message }));
                        tool_messages.push(serde_json::json!({
                            "role": "tool",
                            "tool_call_id": prep.call.id,
                            "content": error_json,
                        }));
                    }
                }
            }
            chat.tools.clips = merged_clips;
            chat.tools.clip_count = merged_clip_count;
            chat.tools.network_bytes = merged_network;
            // The API requires every tool_call to have its tool message before
            // the next user/image message. Append the image follow-ups only
            // after the whole batch of tool results exists.
            chat.messages.extend(tool_messages);
            chat.messages.extend(image_messages);
        }
    }

    /// Read-only tools are safe to retry. Account writes are not: a lost
    /// response must never become a second like / DM / collection.
    fn execute_agent_tool_with_retry(
        &self,
        config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        call: &AgentToolCall,
        step_id: &str,
    ) -> Result<AgentToolOutcome> {
        let attempts = if tool_retryable(&call.name) { 3 } else { 1 };
        let mut last_error = None;
        let mut retried = 0u32;
        for attempt in 0..attempts {
            match self.execute_agent_tool(config, session, state, call, step_id) {
                Ok(outcome) => return Ok(outcome),
                Err(error) => {
                    if attempt + 1 >= attempts || self.cancel_current.load(Ordering::SeqCst) {
                        return Err(if retried > 0 {
                            anyhow!("{error:#}（已自动重试 {retried} 次）")
                        } else {
                            error
                        });
                    }
                    retried += 1;
                    let detail = clip(&format!("{error:#}"), 220);
                    self.agent_with(|agent| {
                        agent.note = format!(
                            "工具 {} 调用失败，正在重试（{}/{}）…",
                            agent_tools::tool_label(&call.name),
                            retried,
                            attempts - 1
                        );
                    });
                    self.agent_push(AgentStepView {
                        id: self.agent_next_id("retry"),
                        kind: "thinking".to_string(),
                        title: "工具重试".to_string(),
                        meta: call.name.clone(),
                        state: "ok".to_string(),
                        detail,
                        thinking: clip(&format!("{error:#}"), 2_000),
                        tool: "retry".to_string(),
                        ..AgentStepView::default()
                    });
                    std::thread::sleep(Duration::from_millis(450 * (attempt as u64 + 1)));
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("工具调用失败")))
    }

    fn execute_agent_tool(
        &self,
        config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        call: &AgentToolCall,
        _step_id: &str,
    ) -> Result<AgentToolOutcome> {
        let args = parse_tool_arguments(&call.arguments)?;
        let outcome = match call.name.as_str() {
            "list_videos" => self.tool_list_videos(config, session, state, &args),
            "open_video" => self.tool_open_video(session, state, &args),
            "subtitles" => self.tool_subtitles(session, state, &args),
            "danmaku" => self.tool_danmaku(session, state, &args),
            "comments" => self.tool_comments(session, state, &args),
            "watch_clip" => self.tool_watch_clip(config, session, state, &args),
            "make_poster" => self.tool_make_poster(session, state, &args),
            "video_keywords" => self.tool_video_keywords(config, session, state, &args),
            "profile_knowledge_add" => self.tool_knowledge_add(
                crate::knowledge::KnowledgeScope::Profile,
                "profile_knowledge_add",
                &args,
            ),
            "profile_knowledge_update" => self.tool_knowledge_update(
                crate::knowledge::KnowledgeScope::Profile,
                "profile_knowledge_update",
                &args,
            ),
            "profile_knowledge_delete" => self.tool_knowledge_delete(
                crate::knowledge::KnowledgeScope::Profile,
                "profile_knowledge_delete",
                &args,
            ),
            "video_knowledge_add" => self.tool_knowledge_add(
                crate::knowledge::KnowledgeScope::Video,
                "video_knowledge_add",
                &args,
            ),
            "video_knowledge_update" => self.tool_knowledge_update(
                crate::knowledge::KnowledgeScope::Video,
                "video_knowledge_update",
                &args,
            ),
            "video_knowledge_delete" => self.tool_knowledge_delete(
                crate::knowledge::KnowledgeScope::Video,
                "video_knowledge_delete",
                &args,
            ),
            "workspace_list" => self.tool_workspace_list(&args),
            "workspace_read" => self.tool_workspace_read(&args),
            "workspace_write" => self.tool_workspace_write(&args),
            "workspace_mkdir" => self.tool_workspace_mkdir(&args),
            "rate_video" => self.tool_rate_video(state, &args),
            "search_videos" => self.tool_search_videos(session, &args),
            "search_users" => self.tool_search_users(session, &args),
            "browse" => self.tool_browse(session, &args),
            "up_info" => self.tool_up_info(session, state, &args),
            "up_videos" => self.tool_up_videos(session, state, &args),
            "related_videos" => self.tool_related_videos(session, state, &args),
            "search_in_video" => self.tool_search_in_video(session, state, &args),
            "video_peaks" => self.tool_video_peaks(session, state, &args),
            "history" => self.tool_history(session, &args),
            "favorites" => self.tool_favorites(session, &args),
            "favorites_manage" => self.tool_favorites_manage(session, &args),
            "favorites_assign" => self.tool_favorites_assign(session, state, &args),
            "favorite" => self.tool_favorite(session, state, &args),
            "favorites_audit" => self.tool_favorites_audit(session, &args),
            "dynamic" => self.tool_dynamic(session, &args),
            "messages" => self.tool_messages(session),
            "dm_sessions" => self.tool_dm_sessions(session, &args),
            "dm_thread" => self.tool_dm_thread(session, &args),
            "dm_send" => self.tool_dm_send(session, &args),
            "player_now" => self.tool_player_now(),
            "watch_bootstrap" => self.tool_watch_bootstrap(config, session, state, &args),
            "cue_plan" => self.tool_cue_plan(&args),
            "cue_clear" => self.tool_cue_clear(&args),
            "my_followings" => self.tool_my_followings(session, &args),
            "collect" => self.tool_collect(session, state, &args),
            "follow" => self.tool_follow(session, state, &args),
            "wait" => self.tool_wait(&args),
            "web_search" => self.tool_web_search(&args),
            "analyze_taste" => self.tool_analyze_taste(),
            "watch_stats" => self.tool_watch_stats(&args),
            other => Err(anyhow!("未知工具：{other}")),
        }?;
        if outcome.content.trim().is_empty() {
            return Err(anyhow!(
                "{} 返回了空内容（工具返回出错）",
                agent_tools::tool_label(&call.name)
            ));
        }
        Ok(outcome)
    }

    fn tool_list_videos(
        &self,
        _config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(4, 20) as usize;
        let mut label = "首页推荐".to_string();
        let mut note = String::new();
        // The page is home-only now. Read a fresh homepage batch instead of
        // trusting old queue rows from the removed favorites source.
        let mut list: Vec<Candidate> = Vec::new();
        match runtime().block_on(agent_tools::fetch_candidates(
            session,
            "home",
            0,
            limit * 2,
        )) {
            Ok(fresh) => {
                label = fresh.label;
                list = fresh
                    .videos
                    .into_iter()
                    .filter(|video| !self.is_watched(&video.bvid).unwrap_or(false))
                    .take(limit)
                    .collect();
                if !state.chat {
                    if let Err(err) = self.enqueue_candidates(&list) {
                        note = format!("候选写入失败：{err:#}");
                    }
                }
            }
            Err(err) => {
                note = format!("读取首页推荐失败：{err:#}");
            }
        }
        state.no_candidates = list.is_empty();
        let videos: Vec<serde_json::Value> = list
            .iter()
            .map(|video| {
                serde_json::json!({
                    "bvid": video.bvid,
                    "title": clip(&video.title, 120),
                    "up_name": video.up_name,
                    "duration": mmss(video.duration_s),
                    "duration_s": video.duration_s,
                    "view": video.view,
                })
            })
            .collect();
        let output = serde_json::json!({
            "source": "home",
            "label": label,
            "count": videos.len(),
            "videos": videos,
            "note": if note.is_empty() {
                "按标题挑一个，然后调用 open_video。".to_string()
            } else {
                note
            },
        });
        Ok(AgentToolOutcome {
            content: pretty_json(&output),
            output: pretty_json(&output),
            summary: if list.is_empty() {
                "没有拿到候选视频".to_string()
            } else {
                format!("{} 条候选 · {}", list.len(), label)
            },
            images: Vec::new(),
            bytes: 0,
            rate: None,
        })
    }

    fn tool_open_video(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("open_video 需要 bvid");
        }
        if let Some(opened) = &state.opened {
            if opened.bvid == bvid {
                let output = if state.chat {
                    video_info_json(opened)
                } else {
                    open_video_json(opened)
                };
                return Ok(AgentToolOutcome {
                    content: pretty_json(&output),
                    output: pretty_json(&output),
                    summary: format!("{} · 已经打开", opened.title),
                    images: Vec::new(),
                    bytes: 0,
                    rate: None,
                });
            }
            // Chat mode may switch videos freely. Drop the per-video cache so
            // clips and scores from the previous video never leak into this one.
            state.opened = None;
            state.movie = None;
            state.movie_bvid.clear();
            state.clip_count = 0;
            state.clips.clear();
            state.rate = None;
        }
        self.progress_note(format!("打开视频 {bvid} · 读取信息与字幕…"));
        let comment_limit = if state.chat { 0 } else { 100 };
        let opened = runtime().block_on(agent_tools::open_video(
            session,
            &self.conclusion_gate,
            &bvid,
            comment_limit,
        ))?;
        self.agent_set_video(&opened);
        self.set_current(Some((opened.bvid.clone(), opened.title.clone())));
        if !state.chat {
            self.mark_queue_running(&opened.bvid);
        }
        let opened_bytes = opened.bytes;
        let output = if state.chat {
            video_info_json(&opened)
        } else {
            open_video_json(&opened)
        };
        let summary = if state.chat {
            format!("{} · {}", clip(&opened.title, 40), mmss(opened.duration_s))
        } else {
            format!(
                "{} · {} · 评论 {} 条 · 字幕 {} 句",
                clip(&opened.title, 40),
                mmss(opened.duration_s),
                opened.comments.len(),
                opened.cues.len()
            )
        };
        state.opened = Some(opened);
        Ok(AgentToolOutcome {
            content: pretty_json(&output),
            output: pretty_json(&output),
            summary,
            images: Vec::new(),
            bytes: opened_bytes,
            rate: None,
        })
    }

    fn tool_video_keywords(
        &self,
        _config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("video_keywords 需要 bvid 或当前打开的视频");
        }
        let interval_s = args
            .get("interval_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(1, 60);
        let include_text = args
            .get("include_text")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        let focus: Vec<String> = args
            .get("focus")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let value = runtime().block_on(self.video_keywords(
            session.clone(),
            &bvid,
            interval_s,
            include_text,
            focus,
        ))?;
        let segments = value
            .get("segments")
            .and_then(|value| value.as_array())
            .map(|items| items.len())
            .unwrap_or(0);
        let keywords = value
            .get("segments")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .map(|item| {
                        item.get("keywords")
                            .and_then(|value| value.as_array())
                            .map(|list| list.len())
                            .unwrap_or(0)
                    })
                    .sum::<usize>()
            })
            .unwrap_or(0);
        Ok(plain_tool_outcome(
            value,
            format!("视频关键字 · {segments} 段 · {keywords} 个"),
        ))
    }

    fn tool_subtitles(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("subtitles 需要 bvid 或当前打开的视频");
        }
        let (duration_s, cues) = match state.opened.as_ref() {
            Some(opened) if opened.bvid == bvid => {
                (opened.duration_s, opened.cues.clone())
            }
            _ => {
                let opened = runtime().block_on(agent_tools::open_video(
                    session,
                    &self.conclusion_gate,
                    &bvid,
                    0,
                ))?;
                (opened.duration_s, opened.cues)
            }
        };
        let start_s = args
            .get("start_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(0)
            .min(duration_s);
        let window_s = args
            .get("window_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(120)
            .clamp(10, 600);
        let end_s = start_s.saturating_add(window_s).min(duration_s);
        const SUBTITLE_CONTENT_BUDGET: usize = 12_000;
        let mut items: Vec<serde_json::Value> = Vec::new();
        let mut used = 0usize;
        let mut truncated = false;
        let mut next_start_s = end_s;
        for cue in cues
            .iter()
            .filter(|cue| cue.end_s > start_s as f64 && cue.start_s < end_s as f64)
        {
            let row = serde_json::json!({
                "at": mmss(cue.start_s.max(0.0) as u64),
                "start_s": (cue.start_s * 10.0).round() / 10.0,
                "end_s": (cue.end_s * 10.0).round() / 10.0,
                "text": clip(&cue.text, 300),
            });
            let size = serde_json::to_string(&row)
                .map(|text| text.chars().count())
                .unwrap_or(0)
                + 1;
            if !items.is_empty() && used + size > SUBTITLE_CONTENT_BUDGET {
                truncated = true;
                let boundary = cue.start_s.max(0.0).ceil() as u64;
                next_start_s = start_s.saturating_add(1).max(boundary.min(end_s));
                break;
            }
            used += size;
            items.push(row);
        }
        let count = items.len();
        let has_more = truncated || end_s < duration_s;
        let next_start = if truncated {
            next_start_s
        } else if end_s < duration_s {
            end_s
        } else {
            duration_s
        };
        let output = serde_json::json!({
            "bvid": bvid,
            "subtitle_source": if cues.is_empty() { "none" } else { "official" },
            "start_s": start_s,
            "end_s": end_s,
            "window_s": window_s,
            "count": count,
            "truncated": truncated,
            "has_more": has_more,
            "next_start_s": next_start,
            "cues": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!(
                "字幕 {}–{} · {} 句{}{}",
                mmss(start_s),
                mmss(end_s),
                count,
                if has_more { " · 还有下一段" } else { "" },
                if truncated {
                    " · 输出较长已截断，从 next_start_s 继续"
                } else {
                    ""
                }
            ),
        ))
    }

    fn tool_danmaku(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("danmaku 需要 bvid 或当前打开的视频");
        }
        let (cid, duration_s) = match state.opened.as_ref() {
            Some(opened) if opened.bvid == bvid => (opened.cid, opened.duration_s),
            _ => {
                let meta = runtime().block_on(session.fish_meta(&bvid))?;
                (meta.cid, meta.duration_s)
            }
        };
        let start_s = args
            .get("start_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(0)
            .min(duration_s);
        let window_s = args
            .get("window_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(120)
            .clamp(10, 600);
        let end_s = start_s.saturating_add(window_s).min(duration_s);
        let rows = runtime().block_on(session.danmaku_range(cid, start_s, end_s));
        let total = rows.len();
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(160)
            .clamp(1, 300) as usize;
        const DANMAKU_CONTENT_BUDGET: usize = 12_000;
        let mut items: Vec<serde_json::Value> = Vec::new();
        let mut used = 0usize;
        let mut truncated = false;
        let mut next_start_s = end_s;
        for item in agent_tools::sample_danmaku(&rows, limit) {
            let text = clip(item.text.trim(), 160);
            if text.is_empty() {
                continue;
            }
            let at_s = (item.progress_ms as f64 / 1000.0 * 10.0).round() / 10.0;
            let row = serde_json::json!({
                "at_s": at_s,
                "at": mmss((item.progress_ms / 1000) as u64),
                "text": text,
            });
            let size = serde_json::to_string(&row)
                .map(|text| text.chars().count())
                .unwrap_or(0)
                + 1;
            if !items.is_empty() && used + size > DANMAKU_CONTENT_BUDGET {
                truncated = true;
                let seconds = item.progress_ms as f64 / 1000.0;
                let boundary = seconds.max(0.0).ceil() as u64;
                next_start_s = start_s.saturating_add(1).max(boundary.min(end_s));
                break;
            }
            used += size;
            items.push(row);
        }
        let count = items.len();
        let has_more = truncated || end_s < duration_s;
        let next_start = if truncated {
            next_start_s
        } else if end_s < duration_s {
            end_s
        } else {
            duration_s
        };
        let output = serde_json::json!({
            "bvid": bvid,
            "start_s": start_s,
            "end_s": end_s,
            "window_s": window_s,
            "total": total,
            "count": count,
            "truncated": truncated,
            "has_more": has_more,
            "next_start_s": next_start,
            "danmaku": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!(
                "弹幕 {}–{} · {} 条{}{}",
                mmss(start_s),
                mmss(end_s),
                total,
                if has_more { " · 还有下一段" } else { "" },
                if truncated {
                    " · 输出较长已截断，从 next_start_s 继续"
                } else {
                    ""
                }
            ),
        ))
    }

    fn tool_comments(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("comments 需要 bvid 或当前打开的视频");
        }
        let aid = match state.opened.as_ref() {
            Some(opened) if opened.bvid == bvid => opened.aid,
            _ => runtime().block_on(session.fish_meta(&bvid))?.aid,
        };
        let sort_hot = args
            .get("sort")
            .and_then(|value| value.as_str())
            .unwrap_or("hot")
            != "new";
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(40)
            .clamp(1, 100) as usize;
        let (comments, total) =
            runtime().block_on(agent_tools::fetch_comments(session, aid, sort_hot, limit))?;
        let items: Vec<serde_json::Value> = comments
            .into_iter()
            .map(|comment| {
                serde_json::json!({
                    "user": comment.user,
                    "like": comment.like,
                    "replies": comment.replies,
                    "time": comment.time,
                    "text": comment.text,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "bvid": bvid,
            "aid": aid,
            "sort": if sort_hot { "hot" } else { "new" },
            "total": total,
            "count": count,
            "comments": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("评论 · {} 条 · 共 {} 条", count, total),
        ))
    }

    fn tool_knowledge_add(
        &self,
        scope: crate::knowledge::KnowledgeScope,
        tool: &str,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let key = args
            .get("key")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim();
        let value = args
            .get("value")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim();
        if key.is_empty() {
            bail!("{tool} 需要 key");
        }
        if value.is_empty() {
            bail!("{tool} 需要 value");
        }
        let item = crate::knowledge::add(
            scope,
            key,
            serde_json::Value::String(value.to_string()),
        )?;
        Ok(plain_tool_outcome(
            serde_json::json!({
                "action": "add",
                "scope": scope.as_str(),
                "key": item.key,
            }),
            format!("已新增{}：{}", scope.item_label(), item.key),
        ))
    }

    fn tool_knowledge_update(
        &self,
        scope: crate::knowledge::KnowledgeScope,
        tool: &str,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let key = args
            .get("key")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim();
        let value = args
            .get("value")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim();
        if key.is_empty() {
            bail!("{tool} 需要 key");
        }
        if value.is_empty() {
            bail!("{tool} 需要 value");
        }
        let item = crate::knowledge::update(
            scope,
            key,
            serde_json::Value::String(value.to_string()),
        )?;
        Ok(plain_tool_outcome(
            serde_json::json!({
                "action": "update",
                "scope": scope.as_str(),
                "key": item.key,
            }),
            format!("已修改{}：{}", scope.item_label(), item.key),
        ))
    }

    fn tool_knowledge_delete(
        &self,
        scope: crate::knowledge::KnowledgeScope,
        tool: &str,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let key = args
            .get("key")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim();
        if key.is_empty() {
            bail!("{tool} 需要 key");
        }
        crate::knowledge::delete(scope, key)?;
        Ok(plain_tool_outcome(
            serde_json::json!({
                "action": "delete",
                "scope": scope.as_str(),
                "key": key,
            }),
            format!("已删除{}：{key}", scope.item_label()),
        ))
    }

    fn tool_workspace_list(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let settings = crate::settings::load();
        let workspace = crate::workspace::Workspace::from_settings(&settings)?;
        let path = args.get("path").and_then(|value| value.as_str()).unwrap_or("");
        let recursive = args
            .get("recursive")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(200) as usize;
        let list = workspace.list(path, recursive, limit)?;
        let count = list.get("count").and_then(|value| value.as_u64()).unwrap_or(0);
        Ok(plain_tool_outcome(list, format!("工作区 · {count} 项")))
    }

    fn tool_workspace_read(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let settings = crate::settings::load();
        let workspace = crate::workspace::Workspace::from_settings(&settings)?;
        let path = args
            .get("path")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if path.trim().is_empty() {
            bail!("workspace_read 需要相对路径 path");
        }
        let encoding = args
            .get("encoding")
            .and_then(|value| value.as_str())
            .unwrap_or("text");
        let max_bytes = args
            .get("max_bytes")
            .and_then(|value| value.as_u64())
            .unwrap_or(65_536) as usize;
        let read = workspace.read(path, encoding, max_bytes)?;
        let bytes = read.get("bytes").and_then(|value| value.as_u64()).unwrap_or(0);
        Ok(plain_tool_outcome(
            read,
            format!("读取 {path} · {bytes} 字节"),
        ))
    }

    fn tool_workspace_write(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let settings = crate::settings::load();
        let workspace = crate::workspace::Workspace::from_settings(&settings)?;
        let path = args
            .get("path")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if path.trim().is_empty() {
            bail!("workspace_write 需要相对路径 path");
        }
        let Some(content) = args.get("content").and_then(|value| value.as_str()) else {
            bail!("workspace_write 需要 content");
        };
        let encoding = args
            .get("encoding")
            .and_then(|value| value.as_str())
            .unwrap_or("text");
        let append = args
            .get("append")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        let written = workspace.write(path, content, encoding, append)?;
        let bytes = written
            .get("bytes")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        Ok(plain_tool_outcome(
            written,
            format!("写入 {path} · {bytes} 字节"),
        ))
    }

    fn tool_workspace_mkdir(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let settings = crate::settings::load();
        let workspace = crate::workspace::Workspace::from_settings(&settings)?;
        let path = args
            .get("path")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if path.trim().is_empty() {
            bail!("workspace_mkdir 需要相对路径 path");
        }
        let made = workspace.mkdir(path)?;
        Ok(plain_tool_outcome(made, format!("新建文件夹 {path}")))
    }

    /// A poster must be a readable article with text, not just pictures. Keep
    /// every text block, cap clips/images, and fill in any missing text body
    /// or visual from the draft / video timeline.
    fn ensure_poster_visuals(
        draft: &mut poster::PosterDraft,
        opened: Option<&OpenedVideo>,
        duration_s: u64,
    ) {
        let duration = duration_s as f64;
        let mut kept = Vec::new();
        let mut clips = 0usize;
        let mut images = 0usize;
        for block in draft.blocks.drain(..) {
            match block {
                text @ poster::PosterBlockDraft::Text { .. } => kept.push(text),
                clip @ poster::PosterBlockDraft::Clip { .. } => {
                    if clips < poster::MAX_CLIPS {
                        clips += 1;
                        kept.push(clip);
                    }
                }
                image @ poster::PosterBlockDraft::Image { .. } => {
                    if images < poster::MAX_IMAGES {
                        images += 1;
                        kept.push(image);
                    }
                }
            }
        }
        let has_text = kept.iter().any(|block| {
            matches!(block, poster::PosterBlockDraft::Text { text, .. } if !text.trim().is_empty())
        });
        if !has_text {
            let mut parts = Vec::new();
            if !draft.take.trim().is_empty() {
                parts.push(draft.take.trim().to_string());
            }
            if !draft.summary.trim().is_empty() {
                parts.push(draft.summary.trim().to_string());
            }
            if !draft.takeaways.is_empty() {
                let bullets = draft
                    .takeaways
                    .iter()
                    .map(|item| item.trim())
                    .filter(|item| !item.is_empty())
                    .take(6)
                    .collect::<Vec<_>>()
                    .join("\n");
                if !bullets.is_empty() {
                    parts.push(bullets);
                }
            }
            if parts.is_empty() {
                if let Some(opened) = opened {
                    let desc = opened.desc.trim();
                    if !desc.is_empty() {
                        parts.push(desc.to_string());
                    } else {
                        parts.push(format!("《{}》的图文画报。", opened.title.trim()));
                    }
                }
            }
            if !parts.is_empty() {
                kept.push(poster::PosterBlockDraft::Text {
                    title: String::new(),
                    text: parts.join("\n\n"),
                });
            }
        }
        draft.blocks = kept;
        let has_clip = draft
            .blocks
            .iter()
            .any(|block| matches!(block, poster::PosterBlockDraft::Clip { .. }));
        let has_image = draft
            .blocks
            .iter()
            .any(|block| matches!(block, poster::PosterBlockDraft::Image { .. }));
        let mut add_clip = !has_clip && duration >= 2.0;
        let mut add_image = !has_image;
        while draft.blocks.len()
            + usize::from(add_clip)
            + usize::from(add_image)
            > poster::MAX_BLOCKS
        {
            let Some(position) = draft
                .blocks
                .iter()
                .rposition(|block| matches!(block, poster::PosterBlockDraft::Text { .. }))
            else {
                break;
            };
            draft.blocks.remove(position);
        }
        if draft.blocks.len() + usize::from(add_clip) + usize::from(add_image)
            > poster::MAX_BLOCKS
        {
            add_clip = false;
            add_image = false;
        }
        let mut clip_range = draft.blocks.iter().find_map(|block| match block {
            poster::PosterBlockDraft::Clip { start_s, end_s, .. } => Some((*start_s, *end_s)),
            _ => None,
        });
        if add_clip {
            let preferred = opened
                .and_then(|opened| {
                    let low = duration * 0.18;
                    let high = duration * 0.72;
                    opened
                        .cues
                        .iter()
                        .find(|cue| {
                            cue.start_s >= low
                                && cue.start_s <= high
                                && cue.text.trim().chars().count() >= 6
                        })
                        .map(|cue| cue.start_s)
                })
                .unwrap_or(duration * 0.28);
            let start = preferred.clamp(0.0, (duration - 1.0).max(0.0));
            let end = (start + 6.0).min(duration);
            if end - start >= 1.0 {
                clip_range = Some((start, end));
                draft.blocks.push(poster::PosterBlockDraft::Clip {
                    start_s: start,
                    end_s: end,
                    title: "关键片段".to_string(),
                    text: "画面演示".to_string(),
                });
            }
        }
        if add_image {
            let mut at = (duration * 0.62).clamp(0.0, (duration - 0.1).max(0.0));
            if let Some((start, end)) = clip_range {
                if at >= start && at <= end {
                    at = (end + 1.5).min((duration - 0.1).max(0.0));
                    if at <= end {
                        at = (start - 1.5).max(0.0);
                    }
                }
            }
            draft.blocks.push(poster::PosterBlockDraft::Image {
                at_s: at,
                title: "关键画面".to_string(),
                caption: String::new(),
            });
        }
    }

    fn tool_make_poster(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let mut draft: poster::PosterDraft =
            serde_json::from_value(args.clone()).context("画报参数格式不正确")?;
        if draft.bvid.trim().is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                draft.bvid = opened.bvid.clone();
                draft.cid = Some(opened.cid);
            }
        }
        if draft.bvid.trim().is_empty() {
            bail!("make_poster 需要 bvid 或当前打开的视频");
        }
        if let Some(opened) = state
            .opened
            .as_ref()
            .filter(|opened| opened.bvid == draft.bvid)
            .cloned()
        {
            Self::ensure_poster_visuals(&mut draft, Some(&opened), opened.duration_s);
        } else if let Ok(meta) = runtime().block_on(session.fish_meta(&draft.bvid)) {
            Self::ensure_poster_visuals(&mut draft, None, meta.duration_s);
        }
        let config = self.config()?;
        let bvid = draft.bvid.clone();
        poster::start(session.clone(), config.watch.ffmpeg.clone(), draft)?;
        Ok(plain_tool_outcome(
            serde_json::json!({
                "bvid": bvid,
                "status": "running",
                "message": "后台正在生成画报，完成后会出现在画报列表。",
            }),
            "已开始生成赛博画报".to_string(),
        ))
    }

    fn tool_watch_clip(
        &self,
        config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            bail!("watch_clip 需要 bvid；它是独立工具，可以直接看任意视频，不依赖当前打开或正在播放的视频");
        }
        // The target video owns this clip. An `open_video` context is only a
        // cache when it happens to be the same BVID; any other target gets its
        // own metadata and must never inherit the opened video's cid/cues.
        let (cid, duration_s, cues) = match state
            .opened
            .as_ref()
            .filter(|opened| opened.bvid == bvid)
        {
            Some(opened) => (
                opened.cid,
                opened.duration_s,
                if state.chat { Vec::new() } else { opened.cues.clone() },
            ),
            None => {
                let meta = runtime()
                    .block_on(session.fish_meta(&bvid))
                    .with_context(|| format!("watch_clip 读取视频信息失败：{bvid}"))?;
                (meta.cid, meta.duration_s, Vec::new())
            }
        };
        let start_s = args
            .get("start_s")
            .and_then(|value| value.as_u64().or_else(|| value.as_f64().map(|f| f.max(0.0) as u64)))
            .unwrap_or(0);
        let duration_s = duration_s.max(1);
        if start_s >= duration_s {
            bail!("start_s 超出视频时长 {}", mmss(duration_s));
        }
        let interval_s = args
            .get("interval_s")
            .and_then(|value| {
                if value.is_null() {
                    None
                } else {
                    value
                        .as_u64()
                        .or_else(|| value.as_f64().map(|f| f.max(0.0) as u64))
                }
            })
            .unwrap_or(1)
            .clamp(1, lab::CLIP_MAX_INTERVAL_S);
        let window_s = args.get("window_s").and_then(|value| {
            if value.is_null() {
                None
            } else {
                value
                    .as_u64()
                    .or_else(|| value.as_f64().map(|f| f.max(0.0) as u64))
            }
        });
        let max_sheets = args.get("max_sheets").and_then(|value| {
            if value.is_null() {
                None
            } else {
                value
                    .as_u64()
                    .or_else(|| value.as_f64().map(|f| f.max(0.0) as u64))
                    .map(|value| value.min(u32::MAX as u64) as u32)
            }
        });
        let plan = lab::plan_clip(duration_s, start_s, interval_s, window_s, max_sheets)?;
        let trim_note = if plan.clamped {
            format!("视频只到 {}，尾部已截到片尾", mmss(duration_s))
        } else {
            String::new()
        };

        let clip_cues = cues;
        let clip_dir = state
            .work_dir
            .join(format!("clip-{:02}", state.clip_count + 1));
        let watch = config.watch_config(true);
        let mut clip: Option<agent_tools::ClipData> = None;
        let started = Instant::now();
        self.progress_note(format!(
            "截取 {}–{} · 读取远端切片…",
            mmss(plan.start_s),
            mmss(plan.end_s)
        ));
        match runtime().block_on(lab::remote_source(session, &bvid, cid)) {
            Ok(source) => {
                // 1) Shared HTTP Range block cache through a loopback proxy.
                // Parallel sheets and repeated calls hit cached 512 KB blocks.
                let mut proxy: Option<crate::fishwatch::media_cache::RangeProxy> = None;
                if let Ok(fetcher) = session.media_range_fetcher(&source.url, &source.referer) {
                    let origin = crate::fishwatch::media_cache::MediaOrigin::new(
                        &bvid,
                        cid,
                        format!("q{}", source.track_id),
                        &source.url,
                        &source.referer,
                    );
                    match crate::fishwatch::media_cache::RangeProxy::start(fetcher, origin) {
                        Ok(started_proxy) => proxy = Some(started_proxy),
                        Err(err) => crate::debug_log(&format!(
                            "watch_clip range cache unavailable bvid={bvid}: {err:#}"
                        )),
                    }
                }
                if let Some(proxy) = proxy.as_ref() {
                    let started_sheets = Instant::now();
                    match lab::build_clip_sheets_url(
                        &watch,
                        &proxy.url(),
                        None,
                        &clip_dir,
                        &plan,
                        &self.cancel_current,
                    ) {
                        Ok(sheets) => {
                            crate::debug_log(&format!(
                                "watch_clip via range bvid={bvid} sheets={} frames={} ms={}",
                                sheets.len(),
                                plan.frame_count,
                                started_sheets.elapsed().as_millis()
                            ));
                            self.progress_note(if state.chat {
                                "生成这一段画面…"
                            } else {
                                "读取这一段字幕与弹幕…"
                            });
                            match runtime().block_on(agent_tools::clip_from_sheets(
                                session,
                                cid,
                                plan.start_s,
                                plan.end_s,
                                &clip_cues,
                                !state.chat,
                                sheets,
                            )) {
                                Ok(data) => clip = Some(data),
                                Err(err) => crate::debug_log(&format!(
                                    "watch_clip range post bvid={bvid} failed: {err:#}"
                                )),
                            }
                        }
                        Err(err) => crate::debug_log(&format!(
                            "watch_clip range failed bvid={bvid}: {err:#}"
                        )),
                    }
                }
                drop(proxy);
                // 2) Legacy direct remote URL fallback.
                if clip.is_none() {
                    let _ = std::fs::remove_dir_all(&clip_dir);
                    self.progress_note(format!(
                        "截取 {}–{} · 读取远端切片…",
                        mmss(plan.start_s),
                        mmss(plan.end_s)
                    ));
                    let started_sheets = Instant::now();
                    match lab::build_clip_sheets_url(
                        &watch,
                        &source.url,
                        Some(source.headers.as_str()),
                        &clip_dir,
                        &plan,
                        &self.cancel_current,
                    ) {
                        Ok(sheets) => {
                            crate::debug_log(&format!(
                                "watch_clip via remote bvid={bvid} sheets={} frames={} ms={}",
                                sheets.len(),
                                plan.frame_count,
                                started_sheets.elapsed().as_millis()
                            ));
                            self.progress_note(if state.chat {
                                "生成这一段画面…"
                            } else {
                                "读取这一段字幕与弹幕…"
                            });
                            match runtime().block_on(agent_tools::clip_from_sheets(
                                session,
                                cid,
                                plan.start_s,
                                plan.end_s,
                                &clip_cues,
                                !state.chat,
                                sheets,
                            )) {
                                Ok(data) => clip = Some(data),
                                Err(err) => crate::debug_log(&format!(
                                    "watch_clip remote post bvid={bvid} failed: {err:#}"
                                )),
                            }
                        }
                        Err(err) => crate::debug_log(&format!(
                            "watch_clip remote failed bvid={bvid}: {err:#}"
                        )),
                    }
                }
            }
            Err(err) => crate::debug_log(&format!(
                "watch_clip remote source bvid={bvid} failed: {err:#}"
            )),
        }
        if clip.is_none() {
            // 3) Last resort: download the whole 720P movie once, then cut
            // locally. The cache is keyed by target BVID so an independent clip
            // never reuses a different video's movie.
            let _ = std::fs::remove_dir_all(&clip_dir);
            self.progress_note("远端切片失败，下载整片后重试…".to_string());
            if state.movie.is_none() || state.movie_bvid != bvid {
                state.movie = None;
                let movie_dir = state.work_dir.join(format!("video-{bvid}"));
                let movie = runtime().block_on(lab::download_movie(
                    &watch,
                    session,
                    &bvid,
                    cid,
                    &movie_dir,
                    None,
                    self.cancel_current.clone(),
                ))?;
                state.network_bytes = state.network_bytes.saturating_add(movie.bytes);
                state.movie = Some(movie);
                state.movie_bvid = bvid.clone();
            }
            clip = Some(runtime().block_on(agent_tools::build_clip(
                &watch,
                session,
                state.movie.as_ref().expect("movie cached"),
                cid,
                &clip_dir,
                &plan,
                &clip_cues,
                !state.chat,
                &self.cancel_current,
            ))?);
        }
        let clip = clip.expect("clip produced");
        state.clip_count += 1;
        let sheet_total = clip.sheets.len();
        let mut images = Vec::new();
        for (index, sheet) in clip.sheets.iter().enumerate() {
            let bytes = std::fs::metadata(&sheet.path)
                .map(|meta| meta.len())
                .unwrap_or(0);
            let label = if sheet_total > 1 {
                format!(
                    "{}–{} · 第 {}/{} 张",
                    mmss(sheet.from_s),
                    mmss(sheet.to_s),
                    index + 1,
                    sheet_total
                )
            } else {
                format!(
                    "{}–{} · 第 {} 张",
                    mmss(sheet.from_s),
                    mmss(sheet.to_s),
                    index + 1
                )
            };
            images.push(self.register_agent_image(
                sheet.path.clone(),
                &label,
                sheet.width,
                sheet.height,
                bytes,
            ));
        }
        let sheet_infos: Vec<serde_json::Value> = plan
            .sheets
            .iter()
            .enumerate()
            .map(|(index, sheet)| {
                let frames = clip
                    .sheets
                    .get(index)
                    .map(|built| built.times.len())
                    .unwrap_or(sheet.times.len());
                serde_json::json!({
                    "index": index + 1,
                    "start_s": sheet.start_s,
                    "end_s": sheet.end_s,
                    "frame_count": frames,
                })
            })
            .collect();
        let subtitle_json: Vec<serde_json::Value> = clip
            .subtitles
            .iter()
            .map(|segment| {
                serde_json::json!({
                    "at": mmss(segment.start_s.max(0.0) as u64),
                    "text": segment.text,
                })
            })
            .collect();
        let danmaku_json: Vec<serde_json::Value> = clip
            .danmaku
            .iter()
            .map(|line| {
                serde_json::json!({
                    "at_s": (line.at_s * 10.0).round() / 10.0,
                    "text": line.text,
                })
            })
            .collect();
        let mut note = if images.is_empty() {
            "没有画面".to_string()
        } else {
            format!(
                "画面拼图随后附上（{} 张，按时间顺序；每张 6×5 格，单格左上角是时间戳）",
                images.len()
            )
        };
        if plan.truncated {
            let next = plan.next_start_s.unwrap_or(plan.end_s);
            note.push_str(&format!(
                "；本次达到 max_sheets={} 张上限，还有画面未返回，下次用 start_s={}（{}）继续",
                plan.max_sheets,
                next,
                mmss(next)
            ));
        }
        if !trim_note.is_empty() {
            note.push('；');
            note.push_str(&trim_note);
        }
        let mut output = serde_json::json!({
            "bvid": bvid,
            "start_s": clip.start_s,
            "end_s": clip.end_s,
            "requested_span_s": plan.requested_span_s,
            "requested_end_s": plan.requested_end_s,
            "clamped": plan.clamped,
            "truncated": plan.truncated,
            "focus": args.get("focus").and_then(|value| value.as_str()).unwrap_or(""),
            "frame_count": clip.frame_count,
            "image_count": images.len(),
            "interval_s": plan.interval_s,
            "frames_per_sheet": lab::CLIP_SHEET_FRAMES,
            "sheet_count": images.len(),
            "max_sheets": plan.max_sheets,
            "sheets": sheet_infos,
            "note": note,
        });
        if let Some(next) = plan.next_start_s {
            output["next_start_s"] = serde_json::json!(next);
        }
        if !state.chat {
            output["subtitle_source"] = serde_json::json!(if clip.subtitles.is_empty() {
                "none"
            } else {
                "official"
            });
            output["subtitles"] = serde_json::json!(subtitle_json);
            output["danmaku_total"] = serde_json::json!(clip.danmaku_total);
            output["danmaku"] = serde_json::json!(danmaku_json);
        }
        state.clips.push(AgentClipRecord {
            start_s: clip.start_s,
            end_s: clip.end_s,
            subtitles: clip.subtitles.len(),
            danmaku: clip.danmaku_total,
            frames: clip.frame_count,
            sheets: clip.sheets.len(),
            subtitle_text: clip
                .subtitles
                .iter()
                .map(|segment| {
                    format!(
                        "[{}] {}",
                        mmss(segment.start_s.max(0.0) as u64),
                        segment.text.trim()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"),
            danmaku_sample: clip
                .danmaku
                .first()
                .map(|line| line.text.clone())
                .unwrap_or_default(),
        });
        let mut summary = if state.chat {
            format!(
                "{}–{} · 每 {}s · {} 帧 / {} 张",
                mmss(clip.start_s),
                mmss(clip.end_s),
                plan.interval_s,
                clip.frame_count,
                images.len()
            )
        } else {
            format!(
                "{}–{} · 每 {}s · 字幕 {} 句 · 弹幕 {} 条（{} 帧 / {} 张）",
                mmss(clip.start_s),
                mmss(clip.end_s),
                plan.interval_s,
                clip.subtitles.len(),
                clip.danmaku_total,
                clip.frame_count,
                images.len()
            )
        };
        if plan.truncated {
            let next = plan.next_start_s.unwrap_or(plan.end_s);
            summary.push_str(&format!(
                " · 已达 {} 张上限，下次从 {} 继续",
                plan.max_sheets,
                mmss(next)
            ));
        }
        if !trim_note.is_empty() {
            summary.push_str(" · ");
            summary.push_str(&trim_note);
        }
        crate::debug_log(&format!(
            "watch_clip done bvid={bvid} sheets={} frames={} interval={} span={}-{} next={:?} clamped={} truncated={} ms={}",
            clip.sheets.len(),
            clip.frame_count,
            plan.interval_s,
            clip.start_s,
            clip.end_s,
            plan.next_start_s,
            plan.clamped,
            plan.truncated,
            started.elapsed().as_millis()
        ));
        Ok(AgentToolOutcome {
            content: pretty_json(&output),
            output: pretty_json(&output),
            summary,
            images,
            bytes: clip.bytes,
            rate: None,
        })
    }

    fn tool_rate_video(
        &self,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let opened_bvid = match state.opened.as_ref() {
            Some(opened) => opened.bvid.clone(),
            None => bail!("还没有打开视频，不能打分"),
        };
        let bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if !bvid.is_empty() && bvid != opened_bvid {
            bail!("rate_video 的 bvid 不是当前视频 {opened_bvid}");
        }
        if args.get("score").is_none() || args.get("verdict").is_none() {
            bail!("rate_video 需要 score 和 verdict");
        }
        let mut rate = parse_verdict(&args.to_string());
        if rate.verdict == "也许" && args.get("verdict").and_then(|v| v.as_str()) != Some("也许") {
            bail!("verdict 只能是 看 / 不看 / 也许");
        }
        if rate.one_line.trim().is_empty() {
            rate.one_line = "Agent 没有写一句话结论".to_string();
        }
        let output = serde_json::json!({
            "accepted": true,
            "bvid": opened_bvid,
            "score": rate.score,
            "verdict": rate.verdict,
            "one_line": rate.one_line,
            "note": "评分卡已生成。",
        });
        let summary = format!("{} · {:.1} 分 · {}", rate.verdict, rate.score, rate.one_line);
        state.rate = Some(rate.clone());
        Ok(AgentToolOutcome {
            content: pretty_json(&output),
            output: pretty_json(&output),
            summary,
            images: Vec::new(),
            bytes: 0,
            rate: Some(rate),
        })
    }

    fn tool_search_videos(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let keyword = args
            .get("keyword")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if keyword.is_empty() {
            bail!("search_videos 需要 keyword");
        }
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(1, 20) as usize;
        let order = args
            .get("order")
            .and_then(|value| value.as_str())
            .unwrap_or("totalrank");
        let page = runtime().block_on(session.search_video(&keyword, 1, order, limit as i64))?;
        let items: Vec<serde_json::Value> = page
            .items
            .into_iter()
            .take(limit)
            .map(|video| {
                serde_json::json!({
                    "bvid": video.bvid,
                    "title": clip(&video.title, 120),
                    "up_name": video.author,
                    "up_mid": video.mid,
                    "duration": video.duration,
                    "view": video.play,
                    "pub_ts": video.pub_ts,
                    "description": clip(&video.description, 180),
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "query": keyword.clone(),
            "order": order,
            "count": count,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("搜索「{}」· {} 条", keyword, count),
        ))
    }

    fn tool_search_users(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let keyword = args
            .get("keyword")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if keyword.is_empty() {
            bail!("search_users 需要 keyword");
        }
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(8)
            .clamp(1, 20) as usize;
        let page = runtime().block_on(session.search_user(&keyword, 1, limit as i64))?;
        let items: Vec<serde_json::Value> = page
            .items
            .into_iter()
            .take(limit)
            .map(|user| {
                serde_json::json!({
                    "mid": user.mid,
                    "name": user.uname,
                    "fans": user.fans,
                    "videos": user.videos,
                    "sign": clip(&user.usign, 160),
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "query": keyword.clone(),
            "count": count,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("搜索「{}」· {} 位 UP", keyword, count),
        ))
    }

    fn tool_browse(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let source = args
            .get("source")
            .and_then(|value| value.as_str())
            .unwrap_or("ranking");
        let rid = args.get("rid").and_then(|value| value.as_i64()).unwrap_or(0);
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(12)
            .clamp(1, 30) as usize;
        let page_no = args
            .get("page")
            .and_then(|value| value.as_u64())
            .unwrap_or(1)
            .max(1) as i64;
        let (label, items) = match source {
            "ranking" => {
                let videos = runtime().block_on(session.ranking(rid))?;
                let items: Vec<serde_json::Value> = videos
                    .into_iter()
                    .take(limit)
                    .map(|video| {
                        serde_json::json!({
                            "bvid": video.bvid,
                            "title": clip(&video.title, 120),
                            "up_name": video.owner,
                            "up_mid": video.owner_mid,
                            "view": video.view,
                            "duration_s": video.duration,
                            "pub_ts": video.pub_ts,
                        })
                    })
                    .collect();
                (format!("全站排行 rid={rid}"), items)
            }
            "region" => {
                let cards = runtime().block_on(session.region_latest(rid, page_no, limit as i64))?;
                let items: Vec<serde_json::Value> = cards
                    .items
                    .into_iter()
                    .take(limit)
                    .map(|video| {
                        serde_json::json!({
                            "bvid": video.bvid,
                            "title": clip(&video.title, 120),
                            "up_name": video.owner,
                            "up_mid": video.owner_mid,
                            "view": video.view,
                            "duration_s": video.duration,
                            "pub_ts": video.pub_ts,
                        })
                    })
                    .collect();
                (format!("分区最新 rid={rid}"), items)
            }
            "hot_search" => {
                let rows = runtime().block_on(session.hot_search())?;
                let items: Vec<serde_json::Value> = rows
                    .into_iter()
                    .take(limit)
                    .map(|row| {
                        serde_json::json!({
                            "keyword": row.keyword,
                            "show_name": row.show_name,
                        })
                    })
                    .collect();
                ("热搜".to_string(), items)
            }
            other => bail!("browse 不支持 source={other}"),
        };
        let count = items.len();
        let output = serde_json::json!({
            "source": source,
            "label": label.clone(),
            "count": count,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("{} · {} 条", label, count),
        ))
    }

    fn resolve_up_mid(
        &self,
        session: &Arc<Session>,
        state: &AgentRunState,
        args: &serde_json::Value,
    ) -> Result<(i64, Vec<serde_json::Value>)> {
        let mut mid = args.get("mid").and_then(|value| value.as_i64()).unwrap_or(0);
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        let keyword = args
            .get("keyword")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() && keyword.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if mid <= 0 && !bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                if opened.bvid == bvid {
                    mid = opened.up_mid as i64;
                }
            }
            if mid <= 0 {
                mid = runtime().block_on(session.fish_meta(&bvid))?.up_mid as i64;
            }
        }
        let mut candidates = Vec::new();
        if mid <= 0 {
            if keyword.is_empty() {
                bail!("需要 mid、keyword 或当前视频");
            }
            let page = runtime().block_on(session.search_user(&keyword, 1, 6))?;
            candidates = page
                .items
                .iter()
                .map(|user| {
                    serde_json::json!({
                        "mid": user.mid,
                        "name": user.uname,
                        "fans": user.fans,
                    })
                })
                .collect();
            let Some(first) = page.items.first() else {
                bail!("没有找到 UP 主：{keyword}");
            };
            mid = first.mid;
        }
        Ok((mid, candidates))
    }

    fn tool_up_info(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let (mid, candidates) = self.resolve_up_mid(session, state, args)?;
        let info = runtime().block_on(session.space_info(mid))?;
        let relation = runtime().block_on(session.relation_state(mid)).unwrap_or(0);
        let name = info.name.clone();
        let fans = info.fans;
        let output = serde_json::json!({
            "mid": mid,
            "name": info.name,
            "face": info.face,
            "sign": clip(&info.sign, 240),
            "level": info.level,
            "fans": fans,
            "friend": info.friend,
            "official": info.official,
            "vip": info.vip,
            "following": relation != 0,
            "relation_state": relation,
            "candidates": candidates,
        });
        Ok(plain_tool_outcome(
            output,
            format!("{name} · {fans} 粉丝"),
        ))
    }

    fn tool_up_videos(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let (mid, _) = self.resolve_up_mid(session, state, args)?;
        let order_arg = args
            .get("order")
            .and_then(|value| value.as_str())
            .unwrap_or("pubdate");
        let order = if order_arg == "click" {
            crate::bilibili::UpOrder::Plays
        } else {
            crate::bilibili::UpOrder::Newest
        };
        let page = args
            .get("page")
            .and_then(|value| value.as_u64())
            .unwrap_or(1)
            .max(1) as u32;
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(20)
            .clamp(1, 30) as usize;
        let (videos, has_more) = runtime().block_on(session.up_videos(mid, order, page))?;
        let items: Vec<serde_json::Value> = videos
            .into_iter()
            .take(limit)
            .map(|video| {
                serde_json::json!({
                    "bvid": video.bvid,
                    "title": clip(&video.title, 120),
                    "cover": video.pic,
                    "up_name": video.owner,
                    "up_mid": video.owner_mid,
                    "view": video.view,
                    "duration_s": video.duration,
                    "pub_ts": video.pub_ts,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "mid": mid,
            "order": if order == crate::bilibili::UpOrder::Plays { "click" } else { "pubdate" },
            "page": page,
            "page_size": 30,
            "has_more": has_more,
            "count": count,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("UP {mid} · 第 {page} 页 · {count} 个视频"),
        ))
    }

    fn tool_related_videos(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(1, 20) as usize;
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            bvid = state
                .opened
                .as_ref()
                .map(|opened| opened.bvid.clone())
                .ok_or_else(|| anyhow!("related_videos 需要 bvid 或先打开一个视频"))?;
        }
        let rows = runtime().block_on(session.related(&bvid))?;
        let items: Vec<serde_json::Value> = rows
            .into_iter()
            .take(limit)
            .map(|video| {
                serde_json::json!({
                    "bvid": video.bvid,
                    "title": clip(&video.title, 120),
                    "up_name": video.owner,
                    "up_mid": video.owner_mid,
                    "view": video.view,
                    "duration_s": video.duration,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "bvid": bvid.clone(),
            "count": count,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("{} 的相关推荐 · {} 条", bvid, count),
        ))
    }

    fn tool_search_in_video(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let opened = state
            .opened
            .as_ref()
            .ok_or_else(|| anyhow!("先用 open_video 打开一个视频"))?;
        let query = args
            .get("query")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if query.is_empty() {
            bail!("search_in_video 需要 query");
        }
        let scope = args
            .get("scope")
            .and_then(|value| value.as_str())
            .unwrap_or("all");
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(20)
            .clamp(1, 30) as usize;
        let needle = query.to_lowercase();
        let mut subtitles = Vec::new();
        let mut comments = Vec::new();
        let mut danmaku = Vec::new();
        if scope == "all" || scope == "subtitle" {
            for cue in &opened.cues {
                if cue.text.to_lowercase().contains(&needle) {
                    subtitles.push(serde_json::json!({
                        "at": mmss(cue.start_s.max(0.0) as u64),
                        "start_s": cue.start_s,
                        "text": clip(&cue.text, 220),
                    }));
                    if subtitles.len() >= limit {
                        break;
                    }
                }
            }
        }
        if scope == "all" || scope == "comment" {
            let comments_to_search = if opened.comments.is_empty() {
                runtime()
                    .block_on(agent_tools::fetch_comments(session, opened.aid, true, 100))
                    .map(|(comments, _)| comments)
                    .unwrap_or_default()
            } else {
                opened.comments.clone()
            };
            for comment in &comments_to_search {
                if comment.text.to_lowercase().contains(&needle) {
                    comments.push(serde_json::json!({
                        "user": comment.user,
                        "like": comment.like,
                        "text": clip(&comment.text, 240),
                    }));
                    if comments.len() >= limit {
                        break;
                    }
                }
            }
        }
        if scope == "all" || scope == "danmaku" {
            let rows = runtime().block_on(session.danmaku_range(
                opened.cid,
                0,
                opened.duration_s,
            ));
            for item in rows {
                if item.text.to_lowercase().contains(&needle) {
                    danmaku.push(serde_json::json!({
                        "at": mmss((item.progress_ms / 1000) as u64),
                        "at_s": item.progress_ms as f64 / 1000.0,
                        "text": clip(&item.text, 160),
                    }));
                    if danmaku.len() >= limit {
                        break;
                    }
                }
            }
        }
        let subtitle_count = subtitles.len();
        let comment_count = comments.len();
        let danmaku_count = danmaku.len();
        let output = serde_json::json!({
            "bvid": opened.bvid,
            "query": query.clone(),
            "scope": scope,
            "subtitles": subtitles,
            "comments": comments,
            "danmaku": danmaku,
        });
        Ok(plain_tool_outcome(
            output,
            format!(
                "「{}」· 字幕 {} · 评论 {} · 弹幕 {}",
                query, subtitle_count, comment_count, danmaku_count
            ),
        ))
    }

    fn tool_video_peaks(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let opened = state
            .opened
            .as_ref()
            .ok_or_else(|| anyhow!("先用 open_video 打开一个视频"))?;
        let window_s = args
            .get("window_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(30)
            .clamp(10, 120);
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(5)
            .clamp(1, 10) as usize;
        let rows = runtime().block_on(session.danmaku_range(
            opened.cid,
            0,
            opened.duration_s,
        ));
        let mut buckets: HashMap<u64, (usize, Vec<String>)> = HashMap::new();
        for item in rows {
            let at_s = (item.progress_ms / 1000) as u64;
            let bucket = at_s / window_s;
            let entry = buckets.entry(bucket).or_insert((0, Vec::new()));
            entry.0 += 1;
            if entry.1.len() < 3 && !item.text.trim().is_empty() {
                entry.1.push(clip(&item.text, 90));
            }
        }
        let mut peaks: Vec<(u64, usize, Vec<String>)> = buckets
            .into_iter()
            .map(|(bucket, (count, samples))| (bucket, count, samples))
            .collect();
        peaks.sort_by(|a, b| b.1.cmp(&a.1));
        let items: Vec<serde_json::Value> = peaks
            .into_iter()
            .take(limit)
            .map(|(bucket, count, samples)| {
                let start_s = bucket * window_s;
                serde_json::json!({
                    "at": format!("{}–{}", mmss(start_s), mmss(start_s + window_s)),
                    "start_s": start_s,
                    "danmaku_count": count,
                    "samples": samples,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "bvid": opened.bvid,
            "window_s": window_s,
            "peaks": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("{} 的弹幕峰值 · 前 {} 段", opened.title.chars().take(18).collect::<String>(), count),
        ))
    }

    fn tool_history(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let source = args
            .get("source")
            .and_then(|value| value.as_str())
            .unwrap_or("history");
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(1, 30) as usize;
        let (label, present, has_more, items) = match source {
            "history" => {
                let page = runtime().block_on(session.history(0, 0, ""))?;
                let has_more = page.has_more;
                let items: Vec<serde_json::Value> = page
                    .items
                    .into_iter()
                    .take(limit)
                    .map(|row| {
                        serde_json::json!({
                            "bvid": row.bvid,
                            "title": clip(&row.title, 120),
                            "up_name": row.author,
                            "duration_s": row.duration,
                            "progress_s": row.progress,
                            "cid": row.cid,
                        })
                    })
                    .collect();
                ("观看历史", "history", has_more, items)
            }
            "watch_later" => {
                let page = runtime().block_on(session.toview())?;
                let items: Vec<serde_json::Value> = page
                    .items
                    .into_iter()
                    .take(limit)
                    .map(|row| {
                        serde_json::json!({
                            "bvid": row.bvid,
                            "aid": row.aid,
                            "title": clip(&row.title, 120),
                            "up_name": row.owner,
                            "duration_s": row.duration,
                            "view": row.view,
                        })
                    })
                    .collect();
                ("稍后再看", "watch_later", false, items)
            }
            other => bail!("history 不支持 source={other}"),
        };
        let count = items.len();
        let output = serde_json::json!({
            "source": present,
            "label": label,
            "count": count,
            "has_more": has_more,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("{} · {} 条", label, count),
        ))
    }

    fn tool_favorites(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let folder_id = args
            .get("folder_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(0);
        if folder_id <= 0 {
            // `fav_folders` intentionally drops the default folder for the
            // 收藏夹推荐 stream. The Agent needs to see and read it too, so the
            // tool uses the full picker list and tags the default row.
            let folders = runtime().block_on(session.fav_folders_all(0))?;
            let items: Vec<serde_json::Value> = folders
                .into_iter()
                .map(|folder| {
                    serde_json::json!({
                        "folder_id": folder.id,
                        "name": folder.name,
                        "count": folder.count,
                        "is_default": folder.is_default(),
                    })
                })
                .collect();
            let count = items.len();
            return Ok(plain_tool_outcome(
                serde_json::json!({
                    "folder_id": 0,
                    "label": "收藏夹分类",
                    "count": count,
                    "items": items,
                }),
                format!("收藏夹分类 · {count} 个"),
            ));
        }
        let page = args
            .get("page")
            .and_then(|value| value.as_u64())
            .unwrap_or(1)
            .clamp(1, 100_000) as i64;
        // The favourites list endpoint rejects ps > 20 with -400; 20 is the
        // real page size even though other feed endpoints accept up to 50.
        let page_size = args
            .get("page_size")
            .or_else(|| args.get("limit"))
            .and_then(|value| value.as_u64())
            .unwrap_or(20)
            .clamp(1, 20) as i64;
        let folders = favorite_folders(session)?;
        let folder = folders
            .iter()
            .find(|folder| folder.id == folder_id)
            .cloned()
            .ok_or_else(|| anyhow!("找不到收藏夹 folder_id={folder_id}"))?;
        let page_data = runtime().block_on(session.fav_list(folder_id, page, page_size))?;
        let items: Vec<serde_json::Value> = page_data
            .items
            .into_iter()
            .map(|row| {
                serde_json::json!({
                    "bvid": row.bvid,
                    "title": clip(&row.title, 120),
                    "up_name": row.upper,
                    "duration_s": row.duration,
                    "view": row.play,
                })
            })
            .collect();
        let count = items.len();
        let total = folder.count as u64;
        let total_pages = if page_size > 0 {
            (total + page_size as u64 - 1) / page_size as u64
        } else {
            0
        };
        let next_page = page_data.has_more.then_some(page + 1);
        let output = serde_json::json!({
            "folder_id": folder_id,
            "label": folder.name,
            "page": page,
            "page_size": page_size,
            "count": count,
            "total": total,
            "total_pages": total_pages,
            "has_more": page_data.has_more,
            "next_page": next_page,
            "items": items,
        });
        let summary = format!(
            "{} · 第 {page}/{total_pages} 页 · {count} 条{}",
            folder.name,
            if page_data.has_more { " · 还有下一页" } else { "" }
        );
        Ok(plain_tool_outcome(output, summary))
    }

    /// Add / remove / overwrite one video's favourite membership. This is
    /// deliberately separate from `collect`, which now only does like / coin.
    fn tool_favorite(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let action = args
            .get("action")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        if !matches!(action.as_str(), "add" | "remove" | "set") {
            bail!("favorite 需要 action=add / remove / set");
        }
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("favorite 需要 bvid 或当前打开的视频");
        }
        let folders = favorite_folders(session)?;
        let folders_arg = args.get("folders");
        if action == "set" && folders_arg.is_none() {
            bail!("set 需要 folders；取消全部收藏请传空数组");
        }
        let target = favorite_targets(&folders, folders_arg, action == "add")?;
        if action == "add" && target.is_empty() {
            bail!("add 需要至少一个收藏夹");
        }
        let (aid, change) = resolve_favorite_change(
            session, state, &bvid, &folders, &target, &action,
        )?;
        let added_names = change
            .added
            .iter()
            .map(|folder| folder.name.clone())
            .collect::<Vec<_>>()
            .join("、");
        let removed_names = change
            .removed
            .iter()
            .map(|folder| folder.name.clone())
            .collect::<Vec<_>>()
            .join("、");
        let summary = match action.as_str() {
            "add" if !added_names.is_empty() => format!("已收藏到 {added_names}"),
            "add" => "已经在目标收藏夹里".to_string(),
            "remove" if !removed_names.is_empty() => format!("已从 {removed_names} 移除"),
            "remove" => "没有需要移除的收藏夹".to_string(),
            "set" => format!(
                "收藏已覆盖{}",
                if added_names.is_empty() && removed_names.is_empty() {
                    "，没有变化".to_string()
                } else {
                    format!(
                        "：+{} / -{}",
                        if added_names.is_empty() { "无".to_string() } else { added_names },
                        if removed_names.is_empty() { "无".to_string() } else { removed_names }
                    )
                }
            ),
            _ => "收藏已更新".to_string(),
        };
        Ok(plain_tool_outcome(
            serde_json::json!({
                "action": action,
                "bvid": bvid,
                "aid": aid,
                "folders": target.iter().map(favorite_folder_json).collect::<Vec<_>>(),
                "added": change.added.iter().map(favorite_folder_json).collect::<Vec<_>>(),
                "removed": change.removed.iter().map(favorite_folder_json).collect::<Vec<_>>(),
            }),
            summary,
        ))
    }

    /// Create, rename or delete an empty favourite folder. The default folder
    /// is protected from deletion; an empty folder is verified from the live
    /// resource list, not just from the folder's cached media_count.
    fn tool_favorites_manage(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let action = args
            .get("action")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        if !matches!(action.as_str(), "create" | "rename" | "delete_empty") {
            bail!("favorites_manage 需要 action=create / rename / delete_empty");
        }
        let folders = favorite_folders(session)?;
        let title = || -> Result<String> {
            let title = args
                .get("title")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();
            if title.is_empty() {
                bail!("需要收藏夹名称 title");
            }
            if title.chars().count() > 40 {
                bail!("收藏夹名称最多 40 个字");
            }
            Ok(title)
        };
        match action.as_str() {
            "create" => {
                let title = title()?;
                if let Some(existing) = folders
                    .iter()
                    .find(|folder| folder.name.trim().eq_ignore_ascii_case(&title))
                {
                    bail!("已经有同名收藏夹「{}」（{}）", existing.name, existing.id);
                }
                let privacy = args
                    .get("privacy")
                    .and_then(|value| value.as_i64())
                    .unwrap_or(0)
                    .clamp(0, 1);
                let id = runtime().block_on(session.fav_create(&title, privacy))?;
                Ok(plain_tool_outcome(
                    serde_json::json!({
                        "action": "create",
                        "folder_id": id,
                        "name": title,
                        "privacy": privacy,
                        "count": 0,
                    }),
                    format!("已新建收藏夹「{title}」（{id}）"),
                ))
            }
            "rename" => {
                let new_title = title()?;
                let selector = args
                    .get("folder_id")
                    .or_else(|| args.get("folder"))
                    .ok_or_else(|| anyhow!("rename 需要 folder_id 或 folder（当前名称）"))?;
                let folder = resolve_favorite_folder(&folders, selector)?;
                if let Some(existing) = folders.iter().find(|item| {
                    item.id != folder.id && item.name.trim().eq_ignore_ascii_case(&new_title)
                }) {
                    bail!("已经有同名收藏夹「{}」（{}）", existing.name, existing.id);
                }
                if folder.name.trim() == new_title {
                    bail!("新名称和当前名称相同");
                }
                runtime().block_on(session.fav_folder_rename(folder.id, &new_title))?;
                Ok(plain_tool_outcome(
                    serde_json::json!({
                        "action": "rename",
                        "folder_id": folder.id,
                        "old_name": folder.name,
                        "name": new_title,
                    }),
                    format!("已将「{}」改名为「{new_title}」", folder.name),
                ))
            }
            "delete_empty" => {
                let selector = args
                    .get("folder_id")
                    .or_else(|| args.get("folder"))
                    .ok_or_else(|| anyhow!("delete_empty 需要 folder_id 或 folder（名称）"))?;
                let folder = resolve_favorite_folder(&folders, selector)?;
                if folder.is_default() {
                    bail!("默认收藏夹不能删除");
                }
                if folder.count > 0 {
                    bail!(
                        "「{}」还有 {} 条视频，不是空收藏夹；先移动或取消收藏后再删",
                        folder.name,
                        folder.count
                    );
                }
                let (rows, _) = runtime().block_on(session.fav_items(folder.id, 1))?;
                if !rows.is_empty() {
                    bail!(
                        "「{}」实际还有 {} 条视频，拒绝删除；请刷新后先清空",
                        folder.name,
                        rows.len()
                    );
                }
                runtime().block_on(session.fav_folder_delete(folder.id))?;
                Ok(plain_tool_outcome(
                    serde_json::json!({
                        "action": "delete_empty",
                        "folder_id": folder.id,
                        "name": folder.name,
                        "verified_empty": true,
                    }),
                    format!("已删除空收藏夹「{}」", folder.name),
                ))
            }
            _ => unreachable!(),
        }
    }

    /// Batch overwrite: `assignments` maps each bvid to its complete target
    /// favourite folders. Videos not named in the dictionary are untouched.
    fn tool_favorites_assign(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let assignments = args
            .get("assignments")
            .and_then(|value| value.as_object())
            .ok_or_else(|| anyhow!("favorites_assign 需要 assignments 字典"))?;
        if assignments.is_empty() {
            bail!("assignments 不能为空");
        }
        if assignments.len() > 30 {
            bail!("一次最多覆盖 30 个视频，请分批调用");
        }
        let folders = favorite_folders(session)?;
        // Resolve every folder selector before writing, so a bad name cannot
        // leave a half-applied batch behind. The aid is resolved per video:
        // deleted videos only have an aid in the folder list.
        let mut prepared = Vec::new();
        for (bvid, value) in assignments {
            let bvid = bvid.trim().to_string();
            if bvid.is_empty() {
                bail!("assignments 里有空 bvid");
            }
            let target = favorite_targets(&folders, Some(value), false)?;
            prepared.push((bvid, target));
        }
        let total = prepared.len();
        let mut updated = Vec::new();
        let mut errors = Vec::new();
        let mut changed = 0usize;
        for (bvid, target) in prepared {
            match resolve_favorite_change(session, state, &bvid, &folders, &target, "set") {
                Ok((aid, change)) => {
                    if !change.added.is_empty() || !change.removed.is_empty() {
                        changed += 1;
                    }
                    updated.push(serde_json::json!({
                        "bvid": bvid,
                        "aid": aid,
                        "added": change.added.iter().map(favorite_folder_json).collect::<Vec<_>>(),
                        "removed": change.removed.iter().map(favorite_folder_json).collect::<Vec<_>>(),
                        "final": target.iter().map(favorite_folder_json).collect::<Vec<_>>(),
                    }));
                }
                Err(error) => {
                    errors.push(serde_json::json!({
                        "bvid": bvid,
                        "error": clip(&format!("{error:#}"), 300),
                    }));
                }
            }
        }
        Ok(plain_tool_outcome(
            serde_json::json!({
                "mode": "overwrite",
                "videos": total,
                "changed": changed,
                "unchanged": total.saturating_sub(changed + errors.len()),
                "updated": updated,
                "errors": errors,
            }),
            format!(
                "覆盖 {} 个视频 · {} 个已更新{}",
                total,
                changed,
                if errors.is_empty() {
                    String::new()
                } else {
                    format!(" · {} 个失败", errors.len())
                }
            ),
        ))
    }

    /// Read-only folder audit for the passive “整理收藏夹” task. It samples the
    /// newest page of each folder instead of walking every page: enough to spot
    /// empty, oversized, mixed-topic and duplicated folders without spending a
    /// hundred requests.
    fn tool_favorites_audit(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let max_folders = args
            .get("max_folders")
            .and_then(|value| value.as_u64())
            .unwrap_or(20)
            .clamp(1, 30) as usize;
        let sample = args
            .get("sample")
            .and_then(|value| value.as_u64())
            .unwrap_or(8)
            .clamp(1, 20) as usize;
        // The full picker list includes the default folder (`默认收藏夹`),
        // which the 收藏夹推荐 stream intentionally hides. It is usually the
        // largest folder, so audit it too.
        let folders = runtime().block_on(session.fav_folders_all(0))?;
        let videos_total: u64 = folders.iter().map(|folder| folder.count as u64).sum();
        let empty_folders: Vec<serde_json::Value> = folders
            .iter()
            .filter(|folder| folder.count == 0)
            .map(|folder| {
                serde_json::json!({
                    "folder_id": folder.id,
                    "name": folder.name,
                    "is_default": folder.is_default(),
                })
            })
            .collect();
        let empty_removable = folders
            .iter()
            .filter(|folder| folder.count == 0 && !folder.is_default())
            .count();
        let mut selected: Vec<_> = folders
            .iter()
            .filter(|folder| folder.count > 0)
            .collect();
        selected.sort_by(|a, b| b.count.cmp(&a.count));
        selected.truncate(max_folders);
        let mut audited = Vec::new();
        let mut owners: HashMap<String, Vec<String>> = HashMap::new();
        let mut suggestions: Vec<String> = Vec::new();
        let mut pushed = std::collections::HashSet::new();
        let mut push_suggestion = |text: String| {
            if pushed.insert(text.clone()) {
                suggestions.push(text);
            }
        };
        for folder in selected {
            let rows = match runtime().block_on(session.fav_items(folder.id, 1)) {
                Ok((rows, _)) => rows,
                Err(error) => {
                    audited.push(serde_json::json!({
                        "folder_id": folder.id,
                        "name": folder.name,
                        "count": folder.count,
                        "error": clip(&format!("{error:#}"), 160),
                    }));
                    continue;
                }
            };
            let rows: Vec<_> = rows.into_iter().take(sample).collect();
            let mut up_counts: HashMap<String, usize> = HashMap::new();
            let mut long_samples = 0usize;
            let mut duration_total = 0u64;
            let mut samples = Vec::new();
            for row in &rows {
                if row.duration >= 3_600 {
                    long_samples += 1;
                }
                duration_total = duration_total.saturating_add(row.duration);
                if !row.owner.trim().is_empty() {
                    *up_counts.entry(row.owner.clone()).or_insert(0) += 1;
                }
                owners
                    .entry(row.bvid.clone())
                    .or_default()
                    .push(folder.name.clone());
                samples.push(serde_json::json!({
                    "bvid": row.bvid,
                    "title": clip(&row.title, 100),
                    "up_name": row.owner,
                    "duration_s": row.duration,
                    "view": row.view,
                }));
            }
            let mut top_ups: Vec<(String, usize)> = up_counts.into_iter().collect();
            top_ups.sort_by(|a, b| b.1.cmp(&a.1));
            let top_ups: Vec<serde_json::Value> = top_ups
                .into_iter()
                .take(5)
                .map(|(name, count)| serde_json::json!({ "name": name, "count": count }))
                .collect();
            let avg_duration = if rows.is_empty() {
                0
            } else {
                duration_total / rows.len() as u64
            };
            if folder.count > 200 {
                push_suggestion(format!(
                    "「{}」有 {} 条，建议按主题或年代拆成 2–3 个夹子。",
                    folder.name, folder.count
                ));
            }
            if top_ups.len() >= 5 {
                push_suggestion(format!(
                    "「{}」抽样里出现 {} 个不同 UP，可能主题混杂，建议按 UP 或主题再分。",
                    folder.name,
                    top_ups.len()
                ));
            }
            if long_samples > 0 {
                push_suggestion(format!(
                    "「{}」抽样有 {} 条一小时以上的长视频，可单独放进「长看」夹子。",
                    folder.name, long_samples
                ));
            }
            audited.push(serde_json::json!({
                "folder_id": folder.id,
                "name": folder.name,
                "count": folder.count,
                "is_default": folder.is_default(),
                "sampled": rows.len(),
                "avg_duration_s": avg_duration,
                "long_samples": long_samples,
                "top_ups": top_ups,
                "samples": samples,
            }));
        }
        let duplicates: Vec<serde_json::Value> = owners
            .iter()
            .filter(|(_, names)| names.len() > 1)
            .take(20)
            .map(|(bvid, names)| {
                serde_json::json!({
                    "bvid": bvid,
                    "folders": names,
                })
            })
            .collect();
        if empty_removable > 0 {
            push_suggestion(format!(
                "有 {} 个空收藏夹，建议删除或合并，避免以后找不到地方放；默认收藏夹不要删。",
                empty_removable
            ));
        }
        if !duplicates.is_empty() {
            push_suggestion(format!(
                "抽样发现 {} 条视频同时出现在多个收藏夹，建议只保留一个主夹。",
                duplicates.len()
            ));
        }
        if videos_total > 500 {
            push_suggestion(format!(
                "全部收藏共 {} 条，已超过 500；建议先清理不看的，再按主题重组。",
                videos_total
            ));
        }
        if suggestions.is_empty() {
            suggestions.push("抽样看起来结构清楚；可以让 Agent 按主题再细看一遍。".to_string());
        }
        let count = audited.len();
        let output = serde_json::json!({
            "folders_total": folders.len(),
            "videos_total": videos_total,
            "empty_folders": empty_folders,
            "audited": audited,
            "duplicates": duplicates,
            "suggestions": suggestions,
            "read_only": true,
            "note": "这是只读审计，抽样自每个收藏夹最新一页；没有执行任何增删改。整理方案需用户确认后才能执行。"
        });
        Ok(plain_tool_outcome(
            output,
            format!("审计 {} 个收藏夹 · 共 {} 条", count, videos_total),
        ))
    }

    fn tool_dynamic(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(10)
            .clamp(1, 30) as usize;
        let offset = args
            .get("offset")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        let page = runtime().block_on(session.dynamic_feed(offset, "all"))?;
        let has_more = page.has_more;
        let next_offset = page.offset;
        let items: Vec<serde_json::Value> = page
            .items
            .into_iter()
            .take(limit)
            .map(|row| {
                serde_json::json!({
                    "author": row.author_name,
                    "author_mid": row.author_mid,
                    "time": row.pub_time,
                    "text": clip(&row.text, 220),
                    "bvid": row.archive_bvid,
                    "title": clip(&row.archive_title, 120),
                    "likes": row.like_count,
                    "comments": row.comment_count,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "count": count,
            "has_more": has_more,
            "next_offset": next_offset,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("关注动态 · {} 条", count),
        ))
    }

    fn tool_messages(&self, session: &Arc<Session>) -> Result<AgentToolOutcome> {
        let unread = runtime().block_on(session.msg_unread())?;
        let output = serde_json::json!({
            "total": unread.total,
            "reply": unread.reply,
            "at": unread.at,
            "like": unread.like,
        });
        Ok(plain_tool_outcome(
            output,
            format!("未读消息 · {} 条", unread.total),
        ))
    }

    /// Recent private-message sessions. The Agent needs the talker id before it
    /// can read a thread or reply, so this is the entry point for both.
    fn tool_dm_sessions(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(20)
            .clamp(1, 50) as usize;
        let sessions = runtime().block_on(session.dm_sessions())?;
        let total = sessions.len();
        let now = now();
        let offset = local_offset();
        let items: Vec<serde_json::Value> = sessions
            .into_iter()
            .take(limit)
            .map(|row| {
                let name = if row.name.trim().is_empty() {
                    "未知用户".to_string()
                } else {
                    row.name
                };
                serde_json::json!({
                    "talker_id": row.talker_id,
                    "name": name,
                    "unread": row.unread,
                    "preview": clip(&row.preview, 140),
                    "time": verdict_time_text(row.at_time, now, offset),
                    "timestamp": row.at_time,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "count": count,
            "total": total,
            "has_more": total > count,
            "sessions": items,
            "note": "按 name 找到对方后，把 talker_id 传给 dm_thread 读取上下文；回复前先读最近消息。",
        });
        Ok(plain_tool_outcome(
            output,
            format!("私信会话 · {count} 个"),
        ))
    }

    /// One page of a private-message thread, oldest to newest. `before_seqno`
    /// pages towards older messages without loading the whole conversation.
    fn tool_dm_thread(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let talker_id = args
            .get("talker_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(0);
        if talker_id <= 0 {
            bail!("dm_thread 需要 talker_id（对方的 UID）");
        }
        let before = args
            .get("before_seqno")
            .and_then(|value| value.as_i64())
            .filter(|value| *value > 0);
        let page = runtime().block_on(async {
            match before {
                Some(end_seqno) => session.dm_messages_before(talker_id, end_seqno).await,
                None => session.dm_messages(talker_id).await,
            }
        })?;
        let my_mid = runtime().block_on(session.account_mid())?;
        let now = now();
        let offset = local_offset();
        let messages: Vec<serde_json::Value> = page
            .messages
            .iter()
            .map(|message| {
                let kind = if message.msg_status == 1 || message.msg_status == 2 {
                    "recalled"
                } else if message.msg_type == 18 {
                    "system"
                } else if !message.image.is_empty() {
                    "image"
                } else {
                    "text"
                };
                let text = if message.text.trim().is_empty() && kind == "image" {
                    "[图片]".to_string()
                } else {
                    clip(&message.text, 1_000)
                };
                let mine = message.sender_uid == my_mid;
                serde_json::json!({
                    "sender_uid": message.sender_uid,
                    "from": if mine { "me" } else { "them" },
                    "mine": mine,
                    "kind": kind,
                    "text": text,
                    "image": message.image,
                    "time": verdict_time_text(message.timestamp, now, offset),
                    "timestamp": message.timestamp,
                    "seqno": message.seqno,
                    "msg_type": message.msg_type,
                    "status": message.msg_status,
                })
            })
            .collect();
        let count = messages.len();
        let output = serde_json::json!({
            "talker_id": talker_id,
            "count": count,
            "has_more": page.has_more,
            "before_seqno": page.min_seqno,
            "messages": messages,
            "note": if page.has_more {
                "要读更早消息，把 before_seqno 传回来。"
            } else {
                "已经到达这段对话的最早一页。"
            },
        });
        Ok(plain_tool_outcome(
            output,
            format!("私信对话 · {count} 条"),
        ))
    }

    /// Send one text private message. The tool description and chat prompt
    /// require an explicit owner request; the recipient and text are never
    /// invented here.
    fn tool_dm_send(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let talker_id = args
            .get("talker_id")
            .and_then(|value| value.as_i64())
            .unwrap_or(0);
        if talker_id <= 0 {
            bail!("dm_send 需要 talker_id（收件人的 UID）");
        }
        let text = args
            .get("text")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if text.is_empty() {
            bail!("dm_send 需要 text");
        }
        let chars = text.chars().count();
        if chars > 500 {
            bail!("私信最多 500 字，当前 {chars} 字");
        }
        runtime().block_on(session.dm_send(talker_id, &text))?;
        let output = serde_json::json!({
            "sent": true,
            "talker_id": talker_id,
            "chars": chars,
            "text": clip(&text, 200),
        });
        Ok(plain_tool_outcome(
            output,
            format!("已发送私信 · {chars} 字"),
        ))
    }

    /// The bound watch window, its playhead and current cue sheet. This is the
    /// hand-off point between the free-form prewatch loop and the live player.
    fn tool_player_now(&self) -> Result<AgentToolOutcome> {
        let binding = self
            .watch_binding()
            .ok_or_else(|| anyhow!("请先在 Agent 的一起看面板连接播放窗口"))?;
        let cues = self
            .watch_cues
            .lock()
            .map(|guard| {
                guard
                    .iter()
                    .filter(|cue| cue.player_id == binding.player_id)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let output = serde_json::json!({
            "player_id": binding.player_id,
            "bvid": binding.bvid,
            "title": binding.title,
            "position_ms": binding.position_ms,
            "duration_ms": binding.duration_ms,
            "position": mmss(binding.position_ms / 1000),
            "duration": mmss(binding.duration_ms / 1000),
            "paused": binding.paused,
            "cues": cues,
        });
        Ok(plain_tool_outcome(
            output,
            format!(
                "一起看 · {} · {}",
                clip(&binding.title, 40),
                mmss(binding.position_ms / 1000)
            ),
        ))
    }

    /// One first-turn bundle: video info, the first window's subtitles and
    /// danmaku, and the 30-frame sheet. It removes the slow opening sequence of
    /// player_now -> open_video -> subtitles -> danmaku -> watch_clip.
    fn tool_watch_bootstrap(
        &self,
        config: &EngineConfig,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let binding = self
            .watch_binding()
            .ok_or_else(|| anyhow!("请先在 Agent 的一起看面板连接播放窗口"))?;
        let start_s = args
            .get("start_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(binding.position_ms / 1000);
        let interval_s = args
            .get("interval_s")
            .and_then(|value| value.as_u64())
            .unwrap_or(5);
        if interval_s < 1 || interval_s > lab::CLIP_MAX_INTERVAL_S {
            bail!("interval_s 要在 1–{} 秒之间", lab::CLIP_MAX_INTERVAL_S);
        }
        let focus = args
            .get("focus")
            .and_then(|value| value.as_str())
            .unwrap_or("");

        let open = self.tool_open_video(
            session,
            state,
            &serde_json::json!({ "bvid": binding.bvid }),
        )?;
        let window_s = interval_s.saturating_mul(30);
        // Opening gifts must never be all-or-nothing: a CDN/ffmpeg failure in
        // one channel should still let the model cue from the others.
        let subtitles = self.tool_subtitles(
            session,
            state,
            &serde_json::json!({ "start_s": start_s, "window_s": window_s }),
        );
        let danmaku = self.tool_danmaku(
            session,
            state,
            &serde_json::json!({ "start_s": start_s, "window_s": window_s, "limit": 160 }),
        );
        let window_outcome = self.tool_watch_clip(
            config,
            session,
            state,
            &serde_json::json!({
                "bvid": binding.bvid,
                "start_s": start_s,
                "interval_s": interval_s,
                "focus": if focus.is_empty() { "一起看开局窗口" } else { focus },
            }),
        );

        let mut errors: Vec<String> = Vec::new();
        let mut bytes = open.bytes;
        let subtitles_value = match &subtitles {
            Ok(outcome) => {
                bytes = bytes.saturating_add(outcome.bytes);
                outcome.content.trim().parse::<serde_json::Value>().ok()
            }
            Err(error) => {
                errors.push(format!("字幕：{error:#}"));
                None
            }
        };
        let danmaku_value = match &danmaku {
            Ok(outcome) => {
                bytes = bytes.saturating_add(outcome.bytes);
                outcome.content.trim().parse::<serde_json::Value>().ok()
            }
            Err(error) => {
                errors.push(format!("弹幕：{error:#}"));
                None
            }
        };
        let (window_value, images, has_frames) = match window_outcome {
            Ok(outcome) => {
                bytes = bytes.saturating_add(outcome.bytes);
                (
                    outcome.content.trim().parse::<serde_json::Value>().ok(),
                    outcome.images,
                    true,
                )
            }
            Err(error) => {
                errors.push(format!("画面：{error:#}"));
                (
                    Some(serde_json::json!({
                        "error": clip(&format!("{error:#}"), 400),
                        "note": "这一窗口没有拼图；先用字幕和弹幕规划时间轴，下一次 watch_clip 再试画面。",
                    })),
                    Vec::new(),
                    false,
                )
            }
        };
        let note = if has_frames {
            "这是开局礼包。直接根据这份信息 cue_plan；后续窗口再用 watch_clip，不要重复读取开场。"
        } else {
            "开局礼包已返回文字材料，但拼图获取失败。先根据字幕和弹幕 cue_plan；后续 watch_clip 会重试画面。"
        };
        let output = serde_json::json!({
            "player_id": binding.player_id,
            "bvid": binding.bvid,
            "title": binding.title,
            "position_s": start_s,
            "window_s": window_s,
            "video": open.content.trim().parse::<serde_json::Value>().ok(),
            "subtitles": subtitles_value,
            "danmaku": danmaku_value,
            "window": window_value,
            "errors": errors,
            "note": note,
        });
        let text = pretty_json(&output);
        Ok(AgentToolOutcome {
            content: text.clone(),
            output: text,
            summary: if has_frames {
                format!("开局礼包 · {} · 30 帧", clip(&binding.title, 40))
            } else {
                format!("开局礼包 · {} · 画面暂缺", clip(&binding.title, 40))
            },
            images,
            bytes,
            rate: None,
        })
    }

    fn tool_cue_plan(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let player_id = args
            .get("player_id")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if player_id.is_empty() {
            bail!("cue_plan 需要 player_id（先用 player_now 获取）");
        }
        let cues = args
            .get("cues")
            .cloned()
            .ok_or_else(|| anyhow!("cue_plan 需要 cues 数组"))?;
        let mode = args
            .get("mode")
            .and_then(|value| value.as_str())
            .unwrap_or("append");
        let saved = self.watch_plan(&player_id, &cues, mode)?;
        let count = saved.len();
        let output = serde_json::json!({
            "player_id": player_id,
            "count": count,
            "mode": mode,
            "cues": saved,
            "note": "播放器到点会触发；skip_offer 需要用户确认后才会跳转。",
        });
        Ok(plain_tool_outcome(
            output,
            format!("时间轴打点 · {count} 条"),
        ))
    }

    fn tool_cue_clear(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let player_id = args
            .get("player_id")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if player_id.is_empty() {
            bail!("cue_clear 需要 player_id");
        }
        self.watch_clear(&player_id)?;
        Ok(plain_tool_outcome(
            serde_json::json!({ "player_id": player_id, "cleared": true }),
            "已清除时间轴打点",
        ))
    }

    fn tool_my_followings(
        &self,
        session: &Arc<Session>,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let page_no = args
            .get("page")
            .and_then(|value| value.as_u64())
            .unwrap_or(1)
            .max(1) as i64;
        let mid = runtime().block_on(session.account_mid())?;
        let page = runtime().block_on(session.followings(mid, page_no))?;
        let total = page.total.max(0);
        let items: Vec<serde_json::Value> = page
            .items
            .into_iter()
            .map(|user| {
                serde_json::json!({
                    "mid": user.mid,
                    "uname": user.uname,
                    "face": user.face,
                    "sign": clip(&user.sign, 120),
                    "official": user.official,
                })
            })
            .collect();
        let count = items.len();
        let output = serde_json::json!({
            "total": total,
            "page": page.page,
            "page_size": 20,
            "has_more": page.has_more,
            "items": items,
        });
        Ok(plain_tool_outcome(
            output,
            format!("关注 {total} 个 UP 主 · 第 {} 页 · {} 个", page.page, count),
        ))
    }

    fn tool_collect(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let action = args
            .get("action")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if action.is_empty() {
            bail!("collect 需要 action");
        }
        if !matches!(action.as_str(), "like" | "unlike" | "coin") {
            bail!("collect 只支持 like / unlike / coin；收藏请用 favorite 或 favorites_assign");
        }
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if bvid.is_empty() {
            bail!("{action} 需要 bvid 或当前打开的视频");
        }
        match action.as_str() {
            "like" | "unlike" => {
                runtime().block_on(session.like(&bvid, action == "like"))?;
            }
            "coin" => {
                let multiply = args
                    .get("multiply")
                    .and_then(|value| value.as_i64())
                    .unwrap_or(1)
                    .clamp(1, 2);
                let select_like = args
                    .get("select_like")
                    .and_then(|value| value.as_bool())
                    .unwrap_or(false);
                runtime().block_on(session.add_coin(&bvid, multiply, select_like))?;
            }
            _ => unreachable!(),
        }
        let summary = format!("已{}", match action.as_str() {
            "like" => "点赞",
            "unlike" => "取消点赞",
            "coin" => "投币",
            _ => "完成",
        });
        let output = serde_json::json!({
            "accepted": true,
            "action": action,
            "bvid": bvid,
        });
        Ok(plain_tool_outcome(output, summary))
    }

    /// Search the open web through DuckDuckGo's keyless HTML endpoint. The
    /// request uses a separate client and never sends the Bilibili cookies.
    fn tool_web_search(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let query = args
            .get("query")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if query.is_empty() {
            bail!("web_search 需要 query");
        }
        let limit = args
            .get("limit")
            .and_then(|value| value.as_u64())
            .unwrap_or(6)
            .clamp(1, 10) as usize;
        let results = runtime().block_on(crate::fishwatch::websearch::search(&query, limit))?;
        let count = results.len();
        let output = serde_json::json!({
            "query": query,
            "engine": "duckduckgo",
            "results": results,
        });
        Ok(plain_tool_outcome(
            output,
            if count == 0 {
                "没有找到网页结果".to_string()
            } else {
                format!("找到 {count} 条网页结果")
            },
        ))
    }

    /// Pause between Bilibili requests. The model uses this instead of
    /// hammering the API when it has to read many pages in a row.
    fn tool_wait(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let seconds = args
            .get("seconds")
            .and_then(|value| value.as_u64())
            .unwrap_or(2)
            .clamp(1, 5);
        std::thread::sleep(Duration::from_secs(seconds));
        Ok(plain_tool_outcome(
            serde_json::json!({ "waited_s": seconds }),
            format!("已等待 {seconds} 秒"),
        ))
    }

    fn tool_follow(
        &self,
        session: &Arc<Session>,
        state: &mut AgentRunState,
        args: &serde_json::Value,
    ) -> Result<AgentToolOutcome> {
        let action = args
            .get("action")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if !matches!(action.as_str(), "follow" | "unfollow") {
            bail!("follow 需要 action=follow 或 unfollow");
        }
        let mut mid = args.get("mid").and_then(|value| value.as_i64()).unwrap_or(0);
        let mut bvid = args
            .get("bvid")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .trim()
            .to_string();
        if bvid.is_empty() {
            if let Some(opened) = state.opened.as_ref() {
                bvid = opened.bvid.clone();
            }
        }
        if mid <= 0 {
            if bvid.is_empty() {
                bail!("关注/取关需要 mid 或 bvid");
            }
            mid = runtime().block_on(session.fish_meta(&bvid))?.up_mid as i64;
        }
        if mid <= 0 {
            bail!("没有解析到 UP 的 mid");
        }
        let act = if action == "follow" { 1 } else { 2 };
        runtime().block_on(session.relation_modify(mid, act))?;
        let summary = if action == "follow" {
            "已关注".to_string()
        } else {
            "已取关".to_string()
        };
        let output = serde_json::json!({
            "accepted": true,
            "action": action,
            "mid": mid,
            "bvid": bvid,
        });
        Ok(plain_tool_outcome(output, summary))
    }

    fn tool_analyze_taste(&self) -> Result<AgentToolOutcome> {
        let value = runtime().block_on(self.rec_analyze())?;
        let taste = value
            .get("taste")
            .cloned()
            .unwrap_or(value);
        let summary = taste
            .get("summary")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim();
        let summary = if summary.is_empty() {
            "已更新初步观察".to_string()
        } else {
            format!("已更新初步观察：{}", clip(summary, 60))
        };
        Ok(plain_tool_outcome(taste, summary))
    }

    /// Chat tool: read the user's recent home-stream click/watch records.
    /// Watching time comes from the player's local watch ledger (read-only)
    /// and is only counted after a card was opened.
    fn tool_watch_stats(&self, args: &serde_json::Value) -> Result<AgentToolOutcome> {
        let days = args
            .get("days")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(7)
            .clamp(1, 90) as i64;
        let limit = args
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(20)
            .clamp(1, 50) as usize;
        let bvid = args
            .get("bvid")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let marks = local_watch_marks();
        self.rec_sync_watch_with(&marks)?;
        let cutoff = if bvid.is_empty() {
            now() - days * 86_400
        } else {
            0
        };
        let db = self.lock_db()?;
        let where_clause = "FROM rec_items i JOIN rec_groups g ON g.id = i.group_id \
             WHERE g.source LIKE 'home%' AND i.opened_at IS NOT NULL \
             AND (?1 = '' OR i.bvid = ?1) AND (?1 <> '' OR i.opened_at >= ?2)";
        let (count, watched_count, finished_count, total_watched): (i64, i64, i64, i64) = db
            .query_row(
                &format!(
                    "SELECT COUNT(*), \
                     COALESCE(SUM(CASE WHEN i.watched_ms > 0 THEN 1 ELSE 0 END), 0), \
                     COALESCE(SUM(CASE WHEN i.progress >= 0.9 THEN 1 ELSE 0 END), 0), \
                     COALESCE(SUM(i.watched_ms), 0) {}",
                    where_clause
                ),
                params![bvid, cutoff],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap_or((0, 0, 0, 0));
        let mut items = Vec::new();
        if count > 0 {
            let mut statement = db.prepare(&format!(
                "SELECT i.bvid, i.title, i.up_name, i.duration_s, i.opened_at, \
                 i.watched_ms, i.progress, g.label {} \
                 ORDER BY i.opened_at DESC, i.rowid DESC LIMIT ?3",
                where_clause
            ))?;
            let rows = statement.query_map(params![bvid, cutoff, limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, f64>(6)?,
                    row.get::<_, String>(7)?,
                ))
            })?;
            for row in rows {
                let (bvid, title, up_name, duration_s, opened_at, watched_ms, progress, label) =
                    row?;
                let watched_ms = watched_ms.max(0) as u64;
                items.push(serde_json::json!({
                    "bvid": bvid,
                    "title": title,
                    "up_name": up_name,
                    "duration": mmss(duration_s.max(0) as u64),
                    "opened_at": opened_at,
                    "watched_ms": watched_ms,
                    "watched": mmss(watched_ms / 1000),
                    "progress": progress.clamp(0.0, 1.0),
                    "progress_percent": (progress.clamp(0.0, 1.0) * 100.0).round() as i64,
                    "source_batch": label,
                }));
            }
        }
        let total_watched = total_watched.max(0) as u64;
        let output = serde_json::json!({
            "bvid": if bvid.is_empty() { serde_json::Value::Null } else { serde_json::json!(bvid) },
            "days": if bvid.is_empty() { serde_json::json!(days) } else { serde_json::Value::Null },
            "count": count.max(0),
            "summary": {
                "opened": count.max(0),
                "watched": watched_count.max(0),
                "finished": finished_count.max(0),
                "watched_ms": total_watched,
                "watched_total": mmss(total_watched / 1000),
            },
            "items": items,
            "note": "只统计首页视频流里点开过的视频；观看时长和进度来自播放器本地的观看位置，未点开的不在列表里。",
        });
        let summary = if count <= 0 {
            if bvid.is_empty() {
                format!("最近 {days} 天没有点开过首页视频流里的视频")
            } else {
                format!("{bvid} 没有点开记录")
            }
        } else if bvid.is_empty() {
            format!(
                "最近 {days} 天点开 {} 个 · 有观看 {} 个 · 累计 {}",
                count,
                watched_count,
                mmss(total_watched / 1000)
            )
        } else {
            format!(
                "{} 已点开 · 观看 {}",
                clip(
                    items
                        .first()
                        .and_then(|item| item.get("title"))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&bvid),
                    30
                ),
                mmss(total_watched / 1000)
            )
        };
        Ok(plain_tool_outcome(output, summary))
    }

    fn enqueue_candidates(&self, videos: &[Candidate]) -> Result<()> {
        let items: Vec<FeedItem> = videos
            .iter()
            .filter(|video| !video.bvid.trim().is_empty())
            .map(|video| FeedItem {
                bvid: video.bvid.clone(),
                cid: 0,
                aid: 0,
                title: video.title.clone(),
                pic: String::new(),
                owner: video.up_name.clone(),
                owner_mid: 0,
                view: video.view,
                duration: video.duration_s,
                pub_ts: 0,
                track_id: String::new(),
            })
            .collect();
        if items.is_empty() {
            return Ok(());
        }
        let added = self.enqueue_inner(&items, false)?;
        crate::debug_log(&format!("fish agent candidates added={added}"));
        Ok(())
    }

    fn mark_queue_running(&self, bvid: &str) {
        if let Ok(db) = self.lock_db() {
            let _ = db.execute(
                "UPDATE queue SET state = 'running', updated_at = ?2 \
                 WHERE bvid = ?1 AND state = 'pending'",
                params![bvid, now()],
            );
        }
    }

    fn save_agent_verdict(
        &self,
        config: &EngineConfig,
        state: &mut AgentRunState,
        started: Instant,
    ) -> Result<VerdictView> {
        let opened = state
            .opened
            .as_ref()
            .ok_or_else(|| anyhow!("没有打开视频"))?;
        let rate = state
            .rate
            .as_ref()
            .ok_or_else(|| anyhow!("没有拿到评分"))?;
        let total_tokens = state.total_in.saturating_add(state.total_out);
        let agent_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let coverage_s = merged_seconds(&state.clips);
        let coverage = if opened.duration_s > 0 {
            (coverage_s as f64 / opened.duration_s as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let coverage_note = format!(
            "Agent 分 {} 段看了 {} / {}",
            state.clips.len(),
            mmss(coverage_s),
            mmss(opened.duration_s)
        );
        let mut materials = Materials {
            bvid: opened.bvid.clone(),
            cid: opened.cid,
            aid: opened.aid,
            title: opened.title.clone(),
            up_mid: opened.up_mid,
            up_name: opened.up_name.clone(),
            duration_s: opened.duration_s,
            view: opened.view,
            pub_ts: opened.pub_ts,
            cover: opened.cover.clone(),
            tname: opened.tname.clone(),
            desc: opened.desc.clone(),
            transcript_source: "none".to_string(),
            comments: opened
                .comments
                .iter()
                .map(|comment| StoredComment {
                    like: comment.like,
                    text: comment.text.clone(),
                })
                .collect(),
            coverage_note: coverage_note.clone(),
            ..Materials::default()
        };
        let mut subtitle_lines = Vec::new();
        let mut danmaku_total = 0usize;
        for (index, clip) in state.clips.iter().enumerate() {
            if !clip.subtitle_text.trim().is_empty() {
                subtitle_lines.push(format!(
                    "## 第 {} 段 {}–{}\n{}",
                    index + 1,
                    mmss(clip.start_s),
                    mmss(clip.end_s),
                    clip.subtitle_text
                ));
            }
            danmaku_total += clip.danmaku;
            if clip.danmaku > 0 {
                let minute = (clip.start_s / 60) as u32;
                materials.danmaku.push(Peak {
                    minute,
                    count: clip.danmaku.min(u32::MAX as usize) as u32,
                    sample: clip.danmaku_sample.clone(),
                });
            }
        }
        if !subtitle_lines.is_empty() {
            materials.transcript = subtitle_lines.join("\n\n");
            materials.transcript_source = "official".to_string();
        }
        let frames: usize = state.clips.iter().map(|clip| clip.frames).sum();
        let sheets: usize = state.clips.iter().map(|clip| clip.sheets).sum();
        materials.frame_observations = format!(
            "Agent 看了 {} 段拼接画面：{} 帧 / {} 张拼图（每张带时间戳）。",
            state.clips.len(),
            frames,
            sheets
        );
        let subtitles: usize = state.clips.iter().map(|clip| clip.subtitles).sum();

        let steps = vec![
            StepRecord {
                id: "meta".to_string(),
                label: "元数据".to_string(),
                state: "ok".to_string(),
                detail: format!(
                    "{} · {} · {} 播放",
                    clip(&opened.title, 40),
                    mmss(opened.duration_s),
                    opened.view
                ),
                ..StepRecord::default()
            },
            StepRecord {
                id: "comments".to_string(),
                label: "评论".to_string(),
                state: "ok".to_string(),
                detail: format!(
                    "{} 条 · 弹幕 {} 条",
                    opened.comments.len(),
                    danmaku_total
                ),
                ..StepRecord::default()
            },
            StepRecord {
                id: "subtitle".to_string(),
                label: "字幕".to_string(),
                state: if subtitles > 0 { "ok" } else { "skipped" }.to_string(),
                reason: if subtitles > 0 {
                    String::new()
                } else {
                    "这个视频没有字幕".to_string()
                },
                detail: format!("{} 句", subtitles),
                ..StepRecord::default()
            },
            StepRecord {
                id: "frames".to_string(),
                label: "拼接画面".to_string(),
                state: "ok".to_string(),
                detail: format!("{} 帧 / {} 张", frames, sheets),
                ..StepRecord::default()
            },
            StepRecord {
                id: "verdict".to_string(),
                label: "Agent 判定".to_string(),
                state: "ok".to_string(),
                ms: agent_ms,
                tokens: total_tokens,
                detail: format!("{} tok", total_tokens),
                ..StepRecord::default()
            },
        ];
        let evidence = Evidence {
            channels: "meta,comments,subtitle,frames".to_string(),
            coverage,
            coverage_note,
            cost_ms: agent_ms,
            cost_bytes: state.network_bytes,
            cost_tokens: total_tokens,
            steps,
        };
        let view = VerdictView {
            bvid: materials.bvid.clone(),
            title: materials.title.clone(),
            up_name: materials.up_name.clone(),
            cover: materials.cover.clone(),
            score: rate.score,
            verdict: rate.verdict.clone(),
            one_line: rate.one_line.clone(),
            reasons: rate.reasons.clone(),
            tags: rate.tags.clone(),
            quote: rate.quote.clone(),
            at: now(),
            tokens_in: state.total_in,
            tokens_out: state.total_out,
            evidence: evidence.clone(),
        };
        let job = Job {
            bvid: materials.bvid.clone(),
            title: materials.title.clone(),
            attempts: 0,
        };
        let hash = prompt_hash(&config.model, &state.system_prompt, &state.user_prompt);
        self.store_success(
            &job,
            &materials,
            &view,
            &config.model,
            &hash,
            &evidence,
            started.elapsed(),
        )?;
        self.agent_finish_reply(AgentReplyView {
            score: view.score,
            verdict: view.verdict.clone(),
            one_line: view.one_line.clone(),
            reasons: view.reasons.clone(),
            tags: view.tags.clone(),
            quote: view.quote.clone(),
            ms: agent_ms,
            tokens_in: state.total_in,
            tokens_out: state.total_out,
        });
        crate::debug_log(&format!(
            "fish agent saved bvid={} score={:.1} verdict={} clips={} coverage={:.2} tokens={total_tokens}",
            view.bvid,
            view.score,
            view.verdict,
            state.clips.len(),
            coverage
        ));
        Ok(view)
    }

    async fn ask_agent_with_retry(
        &self,
        config: &EngineConfig,
        messages: &[serde_json::Value],
        tools: &serde_json::Value,
        session: &str,
        mut stream: Option<&mut AskStream<'_>>,
    ) -> Result<AgentAsk> {
        let mut last_error = None;
        let mut retried = 0u32;
        for attempt in 0..3u32 {
            if self.cancel_current.load(Ordering::SeqCst) {
                bail!("已取消");
            }
            match self
                .ask_agent(config, messages, tools, session, stream.as_deref_mut())
                .await
            {
                Ok(ask) => return Ok(ask),
                Err(error) => {
                    if attempt >= 2
                        || !model_error_retryable(&error)
                        || self.cancel_current.load(Ordering::SeqCst)
                    {
                        return Err(if retried > 0 {
                            anyhow!("{error:#}（已自动重试 {retried} 次）")
                        } else {
                            error
                        });
                    }
                    retried += 1;
                    self.agent_with(|agent| {
                        agent.note = format!("模型调用失败，正在重试（{retried}/2）…");
                    });
                    self.agent_push(AgentStepView {
                        id: self.agent_next_id("retry"),
                        kind: "thinking".to_string(),
                        title: "模型重试".to_string(),
                        meta: config.model.clone(),
                        state: "ok".to_string(),
                        detail: clip(&format!("{error:#}"), 220),
                        thinking: clip(&format!("{error:#}"), 2_000),
                        tool: "retry".to_string(),
                        ..AgentStepView::default()
                    });
                    tokio::time::sleep(Duration::from_millis(1_200 * (attempt as u64 + 1))).await;
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("模型调用失败")))
    }

    async fn ask_agent(
        &self,
        config: &EngineConfig,
        messages: &[serde_json::Value],
        tools: &serde_json::Value,
        session: &str,
        stream: Option<&mut AskStream<'_>>,
    ) -> Result<AgentAsk> {
        let streaming_requested = stream.is_some();
        let body = agent_request(config, messages, tools, streaming_requested);
        let response = self
            .http
            .post(&config.endpoint)
            .bearer_auth(config.key.trim())
            .header("x-opencode-session", session)
            .json(&body)
            .send()
            .await
            .context("请求模型 API 失败")?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(anyhow!(
                "模型 API 返回 HTTP {}：{}",
                status.as_u16(),
                clip(&text, 300)
            ));
        }
        let is_event_stream = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|value| value.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false);
        if streaming_requested && is_event_stream {
            return read_stream_ask(config, response, stream).await;
        }
        let text = response.text().await.context("读取模型 API 响应失败")?;
        if streaming_requested && text.trim_start().starts_with("data:") {
            return parse_stream_text_ask(config, &text, stream);
        }
        parse_ask_response(&text)
    }

    // -- signals -----------------------------------------------------------

    /// The feed metadata row as the watch plan's starting point. The live
    /// session still asks `x/web-interface/view` in the meta step; this is what
    /// keeps T0 (and a failed meta call) usable offline.
    fn materials_from_db(&self, bvid: &str) -> Result<Materials> {
        let db = self.lock_db()?;
        let row = db
            .query_row(
                "SELECT bvid, cid, title, up_mid, up_name, duration_s, view_count, pub_ts, \
                 cover, tname FROM videos WHERE bvid = ?1",
                params![bvid],
                |row| {
                    Ok(Materials {
                        bvid: row.get(0)?,
                        cid: row.get::<_, i64>(1)?.max(0) as u64,
                        title: row.get(2)?,
                        up_mid: row.get::<_, i64>(3)?.max(0) as u64,
                        up_name: row.get(4)?,
                        duration_s: row.get::<_, i64>(5)?.max(0) as u64,
                        view: row.get::<_, i64>(6)?.max(0) as u64,
                        pub_ts: row.get(7)?,
                        cover: row.get(8)?,
                        tname: row.get(9)?,
                        ..Materials::default()
                    })
                },
            )
            .optional()?;
        row.ok_or_else(|| anyhow!("fish.db 里没有 {bvid} 的元数据"))
    }

    /// Turn a finished poster + its evaluation into standalone facts for the
    /// two knowledge bases: user Profile preferences (`profile`) and reusable
    /// video content facts (`video`). This is deliberately not a summary: each
    /// item must read like "用户喜欢…", "X 的原因是…", "X 会…" or "X 是 Y".
    pub async fn extract_knowledge_facts(
        &self,
        input: &KnowledgeExtractionInput,
    ) -> Result<KnowledgeFacts> {
        let settings = settings::load();
        let config = EngineConfig::from_settings(&settings);
        if config.key.trim().is_empty() {
            bail!("还没有配置模型 API Key，无法提取知识");
        }
        let verdict = match input.verdict.trim() {
            "like" => "喜欢",
            "dislike" => "不喜欢",
            _ => "一般",
        };
        let rating = if input.rating > 0 {
            format!("{} / 5", input.rating)
        } else {
            "未评分".to_string()
        };
        let tags = if input.tags.is_empty() {
            "无".to_string()
        } else {
            input.tags.join("、")
        };
        let likes = if input.likes.is_empty() {
            "无".to_string()
        } else {
            input.likes.join("、")
        };
        let dislikes = if input.dislikes.is_empty() {
            "无".to_string()
        } else {
            input.dislikes.join("、")
        };
        let comment = if input.comment.trim().is_empty() {
            "无".to_string()
        } else {
            clip(input.comment.trim(), 600)
        };
        let system = "你是哔哔姬的知识库整理器。用户刚读完一份赛博画报并做了评价。\
你要把评价和画报内容分别提炼成两个知识库的可复用事实，不要写读后感、摘要或报表。\
知识库一：用户 Profile 知识库（profile），只写用户本人的长期偏好、口味、喜欢/不喜欢、评分理由和对之后推荐有用的注意事项。\
知识库二：视频知识库（video），只写从画报正文里得到的可复用事实、概念、步骤、数字、结论和风险，不写用户偏好。\
规则：\
1. 每条事实必须独立成立，脱离这篇画报也能读懂，用陈述句。\
2. profile 只根据用户评价（结论、评分、优点、缺点、文字）以及画报里明确的偏好线索；video 只根据画报正文，不要编造。\
3. profile 常见句式：用户喜欢…；用户不喜欢…；用户偏好…；用户更看重…。不要写成视频内容概述。\
4. video 常见句式：X 是什么；X 的原因/导致…；X 会…；X 是 Y；做 X 的步骤是…。不要写成用户偏好。\
5. 如果内容类型是 performance（舞蹈/音乐/纯欣赏），video 必须为空数组，只从评价里提取 profile 偏好事实。\
6. 如果内容类型是 recipe / game / knowledge，video 要优先写菜谱、游戏教程、关键步骤、数字和结论。\
7. 每条事实有 title（短标题，最多 20 字）、fact（事实句，最多 80 字）、note（依据或解释，最多 80 字，可空）。\
8. profile 最多 4 条，video 最多 6 条；各按对以后推荐/理解的价值排序；合并重复事实；没有就给空数组。\
9. 只输出 JSON：{\"profile\":[{\"title\":\"...\",\"fact\":\"...\",\"note\":\"...\"}],\"video\":[{\"title\":\"...\",\"fact\":\"...\",\"note\":\"...\"}]}。不要 Markdown、不要解释。";
        let content_type = match input.content_type.trim() {
            "recipe" => "recipe（菜谱）",
            "game" => "game（游戏教程/攻略）",
            "knowledge" => "knowledge（知识解释）",
            "story" => "story（故事/叙事）",
            "lifestyle" => "lifestyle（生活/体验）",
            "performance" => "performance（表演/纯欣赏）",
            "news" => "news（资讯/观点）",
            _ => "other（其他）",
        };
        let user = format!(
            "## 画报标题\n{}\n\n## 画报摘要\n{}\n\n## 画报标签\n{}\n\n## 内容类型\n{}\n\n## 关键结果\n{}\n\n## 画报正文\n{}\n\n## 用户评价\n结论：{}\n评分：{}\n好在哪里：{}\n哪里不好：{}\n用户补充：{}",
            input.title.trim(),
            input.summary.trim(),
            tags,
            content_type,
            input.key_results.trim(),
            clip(input.content.trim(), 8_000),
            verdict,
            rating,
            likes,
            dislikes,
            comment,
        );
        let asked = self
            .ask(&config, &config.model, system, &user, 2_400)
            .await?;
        let raw = extract_json_object(&asked.content).ok_or_else(|| {
            anyhow!(
                "知识提取没有返回 JSON：{}",
                clip(asked.content.trim(), 200)
            )
        })?;
        let value: serde_json::Value =
            serde_json::from_str(raw).context("知识提取 JSON 解析失败")?;
        parse_extracted_knowledge(&value)
    }

    /// Read the video as pictures: sample frames into contact sheets and ask
    /// DeepSeek vision for timestamped facts. This is the only fallback when a
    /// video has no official subtitles; audio is never transcribed.
    async fn vision_transcript(
        &self,
        session: &Arc<Session>,
        opened: &OpenedVideo,
        interval_s: u64,
    ) -> Result<(Vec<crate::fishwatch::transcript::Segment>, String)> {
        let settings = settings::load();
        let config = self.config()?;
        let mut watch =
            watch_config_from_settings(&settings, &config.key, &config.model, &config.endpoint);
        watch.online = true;
        let meta = Meta {
            bvid: opened.bvid.clone(),
            cid: opened.cid,
            aid: opened.aid,
            title: opened.title.clone(),
            up_mid: opened.up_mid,
            up_name: opened.up_name.clone(),
            duration_s: opened.duration_s,
            view: opened.view,
            pub_ts: opened.pub_ts,
            cover: opened.cover.clone(),
            tname: opened.tname.clone(),
            desc: opened.desc.clone(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let built = match lab::build_with_meta(
            &watch,
            session,
            meta,
            interval_s,
            None,
            cancel.clone(),
        )
        .await
        {
            Ok(built) => built,
            Err(error) => return Ok((Vec::new(), format!("{error:#}"))),
        };
        let observed = lab::observe_standalone(
            &watch,
            &built,
            "画面内容、屏幕文字、人物、动作、场景、图表和关键信息",
            None,
            cancel,
        )
        .await;
        let observed = match observed {
            Ok(observed) => observed,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&built.dir);
                return Ok((Vec::new(), format!("{error:#}")));
            }
        };
        let mut segments = Vec::new();
        for sheet in &observed.sheets {
            for (index, tile) in sheet.observation.tiles.iter().enumerate() {
                let at = sheet.times.get(index).copied().unwrap_or(sheet.from_s);
                let mut text = String::new();
                for part in [
                    tile.scene.trim(),
                    tile.action.trim(),
                    tile.details.trim(),
                ] {
                    if part.is_empty() {
                        continue;
                    }
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(part);
                }
                if !tile.onscreen_text.is_empty() {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&tile.onscreen_text.join(" "));
                }
                if !text.is_empty() {
                    segments.push(crate::fishwatch::transcript::Segment {
                        start_s: at as f64,
                        end_s: (at + built.interval_s) as f64,
                        text,
                    });
                }
            }
            if sheet.observation.tiles.is_empty() && !sheet.observation.summary.trim().is_empty() {
                segments.push(crate::fishwatch::transcript::Segment {
                    start_s: sheet.from_s as f64,
                    end_s: sheet.to_s as f64,
                    text: sheet.observation.summary.trim().to_string(),
                });
            }
        }
        let note = format!(
            "画面观察：{} 张拼图 / {} 帧 / {:.1}s",
            built.sheets.len(),
            built.frame_count,
            observed.elapsed_ms as f64 / 1_000.0
        );
        let _ = std::fs::remove_dir_all(&built.dir);
        Ok((segments, note))
    }

    /// Extract keywords for every fixed interval of a video. Official
    /// subtitles are preferred; when there are none the video is watched as
    /// sampled frames and read by DeepSeek vision.
    pub async fn video_keywords(
        &self,
        session: Arc<Session>,
        bvid: &str,
        interval_s: u64,
        include_text: bool,
        focus: Vec<String>,
    ) -> Result<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少 bvid");
        }
        let mut seen = HashSet::new();
        let focus: Vec<String> = focus
            .into_iter()
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty() && name.chars().count() <= 40)
            .filter(|name| seen.insert(name.clone()))
            .take(8)
            .collect();
        let config = self.config()?;
        if config.key.trim().is_empty() {
            bail!("还没有配置模型 API Key，无法提取关键词");
        }
        let interval = interval_s.clamp(1, crate::fishwatch::keywords::MAX_INTERVAL_S);
        let opened = agent_tools::open_video(&session, &self.conclusion_gate, bvid, 0).await?;
        let title = opened.title.clone();
        let mut cues = opened.cues.clone();
        let mut source = "official";
        let mut note = String::new();
        if cues.is_empty() {
            let (segments, vision_note) =
                self.vision_transcript(&session, &opened, interval).await?;
            if segments.is_empty() {
                let note = if vision_note.trim().is_empty() {
                    "没有官方字幕，画面观察也没有生成可用文本。".to_string()
                } else {
                    format!("没有官方字幕；画面观察失败：{vision_note}")
                };
                return Ok(serde_json::json!({
                    "bvid": opened.bvid,
                    "cid": opened.cid,
                    "title": title,
                    "interval_s": interval,
                    "focus": focus,
                    "source": "none",
                    "segments": [],
                    "note": note
                }));
            }
            cues = segments;
            source = "vision";
            note = vision_note;
        }
        let windows = crate::fishwatch::keywords::build_windows(&cues, opened.duration_s, interval);
        if windows.is_empty() {
            return Ok(serde_json::json!({
                "bvid": opened.bvid,
                "cid": opened.cid,
                "title": title,
                "interval_s": interval,
                "focus": focus,
                "source": source,
                "segments": []
            }));
        }
        let mut segments = Vec::with_capacity(windows.len());
        for batch in windows.chunks(crate::fishwatch::keywords::BATCH_WINDOWS) {
            let (system, user) =
                crate::fishwatch::keywords::keyword_prompt(&title, interval, batch, &focus);
            let asked = self
                .ask(&config, &config.model, &system, &user, 16_000)
                .await?;
            let mut parsed = crate::fishwatch::keywords::parse_response(
                &asked.content,
                batch,
                include_text,
                &focus,
            )?;
            segments.append(&mut parsed);
        }
        let mut output = serde_json::json!({
            "bvid": opened.bvid,
            "cid": opened.cid,
            "title": title,
            "interval_s": interval,
            "focus": focus,
            "source": source,
            "segments": segments,
        });
        if !note.trim().is_empty() {
            output["note"] = serde_json::json!(note);
        }
        Ok(output)
    }

    // -- DeepSeek ----------------------------------------------------------

    async fn ask(
        &self,
        config: &EngineConfig,
        model: &str,
        system: &str,
        user: &str,
        max_tokens: u32,
    ) -> Result<Asked> {
        let body = deepseek_request(model, system, user, max_tokens);
        self.ask_json_body(config, &body).await
    }

    async fn ask_with_image(
        &self,
        config: &EngineConfig,
        model: &str,
        system: &str,
        user: &str,
        image_data_url: &str,
        max_tokens: u32,
    ) -> Result<Asked> {
        let body = deepseek_multimodal_request(model, system, user, image_data_url, max_tokens);
        self.ask_json_body(config, &body).await
    }

    async fn ask_json_body(&self, config: &EngineConfig, body: &serde_json::Value) -> Result<Asked> {
        let response = self
            .http
            .post(&config.endpoint)
            .bearer_auth(config.key.trim())
            .header("x-opencode-session", opencode_session("fish"))
            .json(&body)
            .send()
            .await
            .context("请求模型 API 失败")?;
        let status = response.status();
        let text = response.text().await.context("读取模型 API 响应失败")?;
        if !status.is_success() {
            return Err(anyhow!(
                "模型 API 返回 HTTP {}：{}",
                status.as_u16(),
                clip(&text, 300)
            ));
        }
        let parsed: ChatResp =
            serde_json::from_str(&text).map_err(|err| anyhow!("模型 API 响应解析失败：{err}"))?;
        let message = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message);
        let reasoning = message
            .as_ref()
            .map(|message| message.reasoning_content.clone())
            .unwrap_or_default();
        let content = message
            .and_then(|message| message.content)
            .unwrap_or_default();
        if content.trim().is_empty() {
            return Err(anyhow!("模型返回了空内容"));
        }
        let usage = parsed.usage.unwrap_or_default();
        let tokens_cached = usage.cached_tokens();
        let cost_cny = deepseek_cost_cny(
            tokens_cached,
            usage.prompt_tokens.saturating_sub(tokens_cached),
            usage.completion_tokens,
            deepseek_is_peak(SystemTime::now()),
        );
        let response = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|value| serde_json::to_string_pretty(&value).ok())
            .unwrap_or_else(|| clip(&text, 24_000));
        Ok(Asked {
            content,
            reasoning,
            tokens_in: usage.prompt_tokens,
            tokens_out: usage.completion_tokens,
            tokens_cached,
            cost_cny,
            response,
        })
    }

    // -- persistence -------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn store_success(
        &self,
        job: &Job,
        materials: &Materials,
        view: &VerdictView,
        model: &str,
        prompt_hash: &str,
        evidence: &Evidence,
        elapsed: Duration,
    ) -> Result<()> {
        let at = view.at;
        let outline_json = json_or_empty(&materials.outline);
        let comments_json = json_or_empty(&materials.comments);
        let danmaku_json = json_or_empty(&materials.danmaku);
        let reasons_json = json_or_empty(&view.reasons);
        let tags_json = json_or_empty(&view.tags);
        let chars = materials.transcript.chars().count() as i64;
        let source = if materials.transcript.is_empty() {
            "none"
        } else if materials.transcript_source.trim().is_empty() {
            "official"
        } else {
            materials.transcript_source.as_str()
        };
        let channels = evidence.channels_text();
        let steps_json = evidence.steps_json();
        let mut db = self.lock_db()?;
        let tx = db.transaction()?;
        upsert_video(&tx, materials, at)?;
        tx.execute(
            "INSERT INTO watched (bvid, at, source) VALUES (?1, ?2, 'fish') \
             ON CONFLICT(bvid) DO UPDATE SET at = excluded.at, source = excluded.source",
            params![materials.bvid, at],
        )?;
        tx.execute(
            "INSERT INTO signals (bvid, summary, outline_json, transcript, transcript_source, \
             transcript_chars, comments_json, danmaku_json, conclusion_code, fetched_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
             ON CONFLICT(bvid) DO UPDATE SET summary = excluded.summary, \
             outline_json = excluded.outline_json, transcript = excluded.transcript, \
             transcript_source = excluded.transcript_source, \
             transcript_chars = excluded.transcript_chars, \
             comments_json = excluded.comments_json, danmaku_json = excluded.danmaku_json, \
             conclusion_code = excluded.conclusion_code, fetched_at = excluded.fetched_at",
            params![
                materials.bvid,
                materials.summary,
                outline_json,
                materials.transcript,
                source,
                chars,
                comments_json,
                danmaku_json,
                materials.conclusion_code,
                at
            ],
        )?;
        tx.execute(
            "INSERT INTO verdicts (bvid, at, model, prompt_hash, score, verdict, one_line, \
             reasons_json, tags_json, quote, tokens_in, tokens_out, elapsed_ms, error, \
             channels, coverage, coverage_note, cost_ms, cost_bytes, cost_tokens, steps_json) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, NULL, \
             ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            params![
                materials.bvid,
                at,
                model,
                prompt_hash,
                view.score,
                view.verdict,
                view.one_line,
                reasons_json,
                tags_json,
                view.quote,
                view.tokens_in as i64,
                view.tokens_out as i64,
                elapsed.as_millis().min(i64::MAX as u128) as i64,
                channels,
                evidence.coverage,
                evidence.coverage_note,
                evidence.cost_ms as i64,
                evidence.cost_bytes as i64,
                evidence.cost_tokens as i64,
                steps_json
            ],
        )?;
        tx.execute(
            "UPDATE queue SET state = 'done', updated_at = ?2 WHERE bvid = ?1",
            params![job.bvid, at],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Record a failed attempt: `attempts + 1`, state `error`, and a verdict row
    /// carrying the error text (never counted as a watched video).
    fn store_error(&self, job: &Job, err: &anyhow::Error, elapsed: Duration) -> Result<()> {
        let at = now();
        let message = clip(&format!("{err:#}"), 800);
        let mut db = self.lock_db()?;
        let tx = db.transaction()?;
        tx.execute(
            "INSERT INTO verdicts (bvid, at, model, prompt_hash, score, verdict, one_line, \
             reasons_json, tags_json, quote, tokens_in, tokens_out, elapsed_ms, error) \
             VALUES (?1, ?2, '', '', 0, '也许', '', '[]', '[]', '', 0, 0, ?3, ?4)",
            params![
                job.bvid,
                at,
                elapsed.as_millis().min(i64::MAX as u128) as i64,
                message
            ],
        )?;
        tx.execute(
            "UPDATE queue SET state = 'error', attempts = attempts + 1, last_error = ?2, \
             updated_at = ?3 WHERE bvid = ?1",
            params![job.bvid, message, at],
        )?;
        tx.commit()?;
        Ok(())
    }

    // -- small helpers -----------------------------------------------------

    fn config(&self) -> Result<EngineConfig> {
        self.config
            .lock()
            .map(|guard| guard.clone())
            .map_err(|_| anyhow!("养鱼配置锁被污染"))
    }

    fn stale_or_cancelled(&self, generation: u64) -> bool {
        generation != self.generation.load(Ordering::SeqCst)
            || self.stop_requested.load(Ordering::SeqCst)
            || self.cancel_current.load(Ordering::SeqCst)
    }

    fn watch_progress_hook(&self) -> Option<ProgressHook> {
        let weak = self.self_ref.lock().ok()?.clone();
        let engine = weak.upgrade()?;
        Some(Arc::new(move |progress: StepProgress| {
            engine.apply_watch_progress(progress);
        }))
    }

    fn begin_progress(&self, bvid: &str, title: &str) {
        let mut progress = FishProgressView {
            bvid: bvid.to_string(),
            title: title.to_string(),
            state: "running".to_string(),
            note: "开始看片…".to_string(),
            ..FishProgressView::default()
        };
        progress.steps = Vec::new();
        if let Ok(mut slot) = self.progress.lock() {
            *slot = Some(progress.clone());
        }
        self.notify_step(progress);
    }

    /// Open the Agent chat transcript beside the checklist. It carries the
    /// cover / UP / instruction the prompt card paints, which the checklist
    /// does not need.
    fn begin_agent(&self, base: &Materials, config: &EngineConfig) {
        let mut agent = AgentView::begin(&config.instruction, &config.model);
        agent.set_video(
            &base.bvid,
            &base.title,
            &base.up_name,
            &base.cover,
            base.duration_s,
        );
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(agent);
        }
        self.publish();
    }

    fn clear_progress(&self) {
        if let Ok(mut slot) = self.progress.lock() {
            *slot = None;
        }
        if let Ok(mut slot) = self.agent.lock() {
            *slot = None;
        }
        self.publish();
    }

    /// Merge one watch-step event into the checklist. The snapshot and the
    /// step hook both see the same value; `publish` is throttled because a long
    /// vision run emits a note per sheet.
    fn apply_watch_progress(&self, event: StepProgress) {
        // A stopping worker can still deliver one last step event; it must not
        // turn the cancelled checklist back into "running".
        if self.stop_requested.load(Ordering::SeqCst) || self.cancel_current.load(Ordering::SeqCst)
        {
            return;
        }
        let mut view = {
            let Ok(mut slot) = self.progress.lock() else {
                return;
            };
            let progress = slot.get_or_insert_with(|| FishProgressView {
                state: "running".to_string(),
                ..FishProgressView::default()
            });
            progress.index = event.index;
            progress.total = event.total;
            progress.state = if event.state == "running" {
                "running".to_string()
            } else {
                progress.state.clone()
            };
            if !event.detail.trim().is_empty() {
                progress.note = event.detail.clone();
            }
            if event.state != "running" {
                progress.coverage = event.coverage;
                progress.cost_ms = event.cost_ms;
                progress.cost_bytes = event.cost_bytes;
                progress.cost_tokens = event.cost_tokens;
            }
            let step = FishStepView {
                id: event.step.as_str().to_string(),
                label: event.step.label().to_string(),
                state: event.state.to_string(),
                detail: event.detail.clone(),
                ms: event.ms,
                bytes: event.bytes,
                tokens: event.tokens,
            };
            match progress.steps.iter().position(|row| row.id == step.id) {
                Some(index) => progress.steps[index] = step,
                None => progress.steps.push(step),
            }
            progress.clone()
        };
        view.steps.sort_by_key(|row| {
            crate::fishwatch::steps::StepId::from_str(&row.id)
                .and_then(|id| {
                    crate::fishwatch::steps::StepId::ALL
                        .iter()
                        .position(|candidate| *candidate == id)
                })
                .unwrap_or(usize::MAX)
        });
        view.current = view.steps.iter().position(|row| row.state == "running");
        if let Ok(mut slot) = self.progress.lock() {
            *slot = Some(view.clone());
        }
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.apply_step(&event);
            }
        }
        self.notify_step(view);
        self.publish_throttled();
    }

    fn progress_note(&self, note: impl Into<String>) {
        let note = note.into();
        let view = {
            let Ok(mut slot) = self.progress.lock() else {
                return;
            };
            let Some(progress) = slot.as_mut() else {
                return;
            };
            progress.note = note.clone();
            progress.state = "running".to_string();
            progress.clone()
        };
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.set_note(&note);
            }
        }
        self.notify_step(view);
        self.publish_throttled();
    }

    fn agent_begin_thinking(&self, model: &str, system: &str, user: &str, request: &str) {
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.begin_thinking(model, system, user, request);
            }
        }
        self.publish();
    }

    fn agent_finish_thinking(
        &self,
        ms: u64,
        tokens_in: u64,
        tokens_out: u64,
        answer_chars: usize,
        response: &str,
    ) {
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.finish_thinking(ms, tokens_in, tokens_out, answer_chars, response);
            }
        }
        self.publish();
    }

    fn agent_finish_reply(&self, reply: AgentReplyView) {
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.finish_reply(reply);
            }
        }
        self.publish();
    }

    fn finish_progress(&self, state: &str, note: impl Into<String>) {
        let note = note.into();
        let view = {
            let Ok(mut slot) = self.progress.lock() else {
                return;
            };
            let Some(progress) = slot.as_mut() else {
                return;
            };
            progress.state = state.to_string();
            progress.current = None;
            progress.note = note.clone();
            progress.clone()
        };
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                agent.finish(state, &note);
            }
        }
        self.notify_step(view);
        self.publish();
    }

    fn notify_step(&self, view: FishProgressView) {
        let hook = self.step_hook.lock().ok().and_then(|slot| slot.clone());
        if let Some(hook) = hook {
            hook(view);
        }
    }

    fn publish_throttled(&self) {
        let Ok(mut last) = self.last_progress_publish.lock() else {
            return;
        };
        if last.map_or(true, |at| at.elapsed() >= Duration::from_millis(200)) {
            *last = Some(Instant::now());
            drop(last);
            self.publish();
        }
    }

    pub(crate) fn lock_db(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.db.lock().map_err(|_| anyhow!("fish.db 锁被污染"))
    }

    fn set_current(&self, value: Option<(String, String)>) {
        if let Ok(mut guard) = self.current.lock() {
            *guard = value;
        }
    }

    fn set_state(&self, next: FishState) {
        {
            match self.state.lock() {
                Ok(mut guard) => *guard = next,
                Err(poisoned) => *poisoned.into_inner() = next,
            }
        }
        self.publish();
    }

    /// Update the state only if this worker still owns the latest generation.
    fn set_state_if_current(&self, generation: u64, next: FishState) {
        if generation == self.generation.load(Ordering::SeqCst) {
            self.set_state(next);
        }
    }

    fn publish(&self) {
        let hook = self.hook.lock().ok().and_then(|slot| slot.clone());
        if let Some(hook) = hook {
            hook(self.snapshot());
        }
    }

    // -- recommendation tracking -------------------------------------------

    /// Persist one recommendation group (what the Agent recommended) and its
    /// items. Clicking an item later only sets `opened_at` on that item; there
    /// is no separate event log.
    fn rec_record(
        &self,
        source: &str,
        label: &str,
        items: &[RecInput],
    ) -> Result<serde_json::Value> {
        let mut clean = Vec::new();
        let mut seen = HashSet::new();
        for item in items {
            let bvid = item.bvid.trim().to_string();
            if bvid.is_empty() || !seen.insert(bvid.clone()) {
                continue;
            }
            let mut item = item.clone();
            item.bvid = bvid;
            clean.push(item);
            if clean.len() >= 80 {
                break;
            }
        }
        if clean.is_empty() {
            bail!("没有可记录的视频");
        }
        let group_id = {
            let mut db = self.lock_db()?;
            let tx = db.transaction()?;
            tx.execute(
                "INSERT INTO rec_groups (created_at, source, label) VALUES (?1, ?2, ?3)",
                params![now(), source.trim(), clip(label.trim(), 80)],
            )?;
            let group_id = tx.last_insert_rowid();
            for (rank, item) in clean.iter().enumerate() {
                let tags =
                    serde_json::to_string(&item.tags).unwrap_or_else(|_| "[]".to_string());
                tx.execute(
                    "INSERT INTO rec_items (group_id, bvid, title, up_name, cover, duration_s, \
                     tags_json, rank, reason) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        group_id,
                        item.bvid,
                        clip(&item.title, 200),
                        clip(&item.up_name, 120),
                        item.cover,
                        item.duration_s as i64,
                        tags,
                        rank as i64,
                        clip(&item.reason, 300),
                    ],
                )?;
            }
            // Keep the database bounded: only the latest 50 home-stream groups
            // survive, and legacy Agent-chat groups are dropped entirely.
            tx.execute("DELETE FROM rec_groups WHERE source NOT LIKE 'home%'", [])?;
            tx.execute(
                "DELETE FROM rec_groups WHERE id NOT IN (SELECT id FROM rec_groups \
                 WHERE source LIKE 'home%' ORDER BY created_at DESC, id DESC LIMIT 50)",
                [],
            )?;
            tx.commit()?;
            group_id
        };
        self.rec_group(group_id)
    }

    /// Record one loaded block of the home video stream as a group. Items are
    /// the raw feed cards (bvid/title/owner/pic/duration); the group id is
    /// returned so the renderer can attach it to those cards for click
    /// tracking.
    pub fn rec_record_feed(
        &self,
        source: &str,
        label: &str,
        items: &[serde_json::Value],
    ) -> Result<serde_json::Value> {
        let mut inputs = Vec::new();
        for item in items {
            let bvid = item
                .get("bvid")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if bvid.is_empty() {
                continue;
            }
            let title = item
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let up_name = item
                .get("up_name")
                .or_else(|| item.get("owner"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let cover = item
                .get("cover")
                .or_else(|| item.get("pic"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let duration_s = item
                .get("duration_s")
                .and_then(serde_json::Value::as_u64)
                .or_else(|| {
                    item.get("duration")
                        .and_then(serde_json::Value::as_u64)
                })
                .unwrap_or(0);
            let tags = string_items(item.get("tags"), 8, 30);
            inputs.push(RecInput {
                bvid,
                title,
                up_name,
                cover,
                duration_s,
                tags,
                reason: String::new(),
            });
        }
        if inputs.is_empty() {
            bail!("没有可记录的视频");
        }
        let source = source.trim();
        let source = if source.starts_with("home") {
            source.to_string()
        } else {
            "home".to_string()
        };
        self.rec_record(&source, label, &inputs)
    }

    /// Mark one recommendation item as opened (idempotent) and refresh its
    /// watch progress from the player's local ledger.
    pub fn rec_open(&self, group_id: i64, bvid: &str) -> Result<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少 bvid");
        }
        {
            let db = self.lock_db()?;
            let exists: i64 = db.query_row(
                "SELECT EXISTS(SELECT 1 FROM rec_items WHERE group_id = ?1 AND bvid = ?2)",
                params![group_id, bvid],
                |row| row.get(0),
            )?;
            if exists == 0 {
                bail!("推荐项不存在");
            }
            db.execute(
                "UPDATE rec_items SET opened_at = ?3 \
                 WHERE group_id = ?1 AND bvid = ?2 AND opened_at IS NULL",
                params![group_id, bvid, now()],
            )?;
        }
        let marks = local_watch_marks();
        self.rec_sync_watch_with(&marks)?;
        self.rec_group_value(group_id)
    }

    /// One recommendation group with live opened/watch state. The UI card
    /// polls this while the video plays so the watched time catches up.
    pub fn rec_group(&self, group_id: i64) -> Result<serde_json::Value> {
        let marks = local_watch_marks();
        self.rec_sync_watch_with(&marks)?;
        self.rec_group_value(group_id)
    }

    /// Numeric summary only (for the compact stats page). Counts come from
    /// the retained home-stream groups (at most the latest 50).
    pub fn rec_stats(&self) -> Result<serde_json::Value> {
        let db = self.lock_db()?;
        let total_groups: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM rec_groups WHERE source LIKE 'home%'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let total_items: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM rec_items WHERE group_id IN \
                 (SELECT id FROM rec_groups WHERE source LIKE 'home%')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let opened_items: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM rec_items WHERE opened_at IS NOT NULL \
                 AND group_id IN (SELECT id FROM rec_groups WHERE source LIKE 'home%')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let open_rate = if total_items > 0 {
            opened_items as f64 / total_items as f64
        } else {
            0.0
        };
        Ok(serde_json::json!({
            "summary": {
                "groups": total_groups.max(0),
                "items": total_items.max(0),
                "opened": opened_items.max(0),
                "open_rate": open_rate,
            }
        }))
    }

    /// All recommendation groups (newest first) plus aggregate stats and the
    /// latest LLM taste profile.
    pub fn rec_list(&self, limit: usize) -> Result<serde_json::Value> {
        let marks = local_watch_marks();
        self.rec_sync_watch_with(&marks)?;
        let (groups, summary) = {
            let db = self.lock_db()?;
            let groups = self.rec_load_groups_with(&db, limit)?;
            let total_groups: i64 = db
                .query_row(
                    "SELECT COUNT(*) FROM rec_groups WHERE source LIKE 'home%'",
                    [],
                    |row| row.get(0),
                )
                .unwrap_or(0);
            let total_items: i64 = db
                .query_row(
                    "SELECT COUNT(*) FROM rec_items WHERE group_id IN \
                     (SELECT id FROM rec_groups WHERE source LIKE 'home%')",
                    [],
                    |row| row.get(0),
                )
                .unwrap_or(0);
            let opened_items: i64 = db
                .query_row(
                    "SELECT COUNT(*) FROM rec_items WHERE opened_at IS NOT NULL \
                     AND group_id IN (SELECT id FROM rec_groups WHERE source LIKE 'home%')",
                    [],
                    |row| row.get(0),
                )
                .unwrap_or(0);
            let watched_ms: i64 = db
                .query_row(
                    "SELECT COALESCE(SUM(watched_ms), 0) FROM rec_items WHERE group_id IN \
                     (SELECT id FROM rec_groups WHERE source LIKE 'home%')",
                    [],
                    |row| row.get(0),
                )
                .unwrap_or(0);
            let open_rate = if total_items > 0 {
                opened_items as f64 / total_items as f64
            } else {
                0.0
            };
            let summary = serde_json::json!({
                "groups": total_groups.max(0),
                "items": total_items.max(0),
                "opened": opened_items.max(0),
                "open_rate": open_rate,
                "watched_ms": watched_ms.max(0) as u64,
            });
            (groups, summary)
        };
        let taste = self.rec_taste_get()?;
        let run = self.rec_taste_run_get()?;
        Ok(serde_json::json!({
            "groups": groups,
            "summary": summary,
            "taste": taste,
            "run": run,
        }))
    }

    /// Ask the model to summarize tentative preferences from the recent home
    /// stream groups. The prompt forbids absolute claims: one or two batches
    /// can only suggest directions to test, never a fixed user profile. The
    /// result is stored in `kv('rec_taste')` and injected into later chat turns.
    pub async fn rec_analyze(&self) -> Result<serde_json::Value> {
        let config = self.config()?;
        if config.key.trim().is_empty() {
            bail!("还没有配置模型 API Key，无法分析偏好");
        }
        let marks = local_watch_marks();
        self.rec_sync_watch_with(&marks)?;
        let groups = {
            let db = self.lock_db()?;
            // The database keeps at most the latest 50 home batches; feed all
            // of them to the fixed taste-analysis prompt (no truncation).
            self.rec_load_groups_with(&db, 200)?
        };
        if groups.is_empty() {
            bail!("还没有首页视频流记录，先在首页加载一批视频");
        }
        let (user, videos_analyzed, opened_analyzed) = rec_taste_input(&groups);

        let system = "你是哔哔姬的首页视频流点击观察分析器。输入包含用户首页视频流最近保留的全部批次（每批列出全部视频并标记打开状态）以及所有已打开观看视频的汇总；请完整覆盖全部批次，\
以及其中哪些视频被点开、观看了多久，给出暂时的、可继续验证的偏好假设，供之后推荐做小范围测试参考。\n\
这是少量点击行为的观察，不是对用户长期偏好的定论。\n\
规则：\n\
1. 只描述给出的样本：用「最近 N 批里」「点开的 M 个中」这类带范围的说法，不要说成全称结论。\n\
2. 禁止绝对化表达：不要使用 绝对、从不、永远、一定、完全、只喜欢、讨厌、反感、用户是… 等词语；\
也不要把未点开或短时间观看直接说成不喜欢。\n\
3. 未点开可能是位置、封面、标题、时段、已看过等原因；点开但很快关掉可能是误点或已看过。\n\
4. 输出分三层：observations（样本里实际发生了什么，带数量）、tentative_likes（下次可以少量测试的方向）、\
tentative_avoids（可以暂时降低权重、但仍需验证的方向）、next_test（下一步如何小范围验证）。\n\
5. 置信度：推荐组少于 5 或点开少于 3 时 confidence 必须是 low，且 summary 要明确说样本太少、暂时看不出稳定偏好；其余最多 medium。\n\
6. summary 不超过 120 字，只说当前观察与不确定性。\n\
7. 只输出 JSON：{\"summary\":\"...\",\"observations\":[\"...\"],\"tentative_likes\":[\"...\"],\
\"tentative_avoids\":[\"...\"],\"next_test\":[\"...\"],\"confidence\":\"low|medium|high\"}。\
observations 最多 6 条，tentative_likes / tentative_avoids 最多 6 条，next_test 最多 4 条。不要 Markdown、不要解释。";
        let started = Instant::now();
        let asked = self
            .ask(&config, &config.model, system, &user, 1_400)
            .await?;
        let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let profile = parse_rec_taste(
            &asked.content,
            groups.len(),
            videos_analyzed,
            opened_analyzed,
            &config.model,
        );
        self.rec_taste_store(&profile)?;
        let run = serde_json::json!({
            "created_at": now(),
            "model": config.model,
            "groups_analyzed": groups.len(),
            "videos_analyzed": videos_analyzed,
            "opened_analyzed": opened_analyzed,
            "system": system,
            "input": user,
            "raw": asked.content,
            "taste": profile,
            "tokens_in": asked.tokens_in,
            "tokens_out": asked.tokens_out,
            "tokens_cached": asked.tokens_cached,
            "cost_cny": asked.cost_cny,
            "elapsed_ms": elapsed_ms,
        });
        self.rec_taste_run_store(&run)?;
        crate::debug_log(&format!(
            "rec taste updated groups={} videos={} opened={} model={}",
            groups.len(),
            videos_analyzed,
            opened_analyzed,
            config.model
        ));
        Ok(serde_json::json!({ "taste": profile, "run": run }))
    }

    fn rec_group_value(&self, group_id: i64) -> Result<serde_json::Value> {
        let db = self.lock_db()?;
        self.rec_group_value_with(&db, group_id)
    }

    fn rec_group_value_with(
        &self,
        db: &Connection,
        group_id: i64,
    ) -> Result<serde_json::Value> {
        let (id, created_at, source, label): (i64, i64, String, String) = db
            .query_row(
                "SELECT id, created_at, source, label FROM rec_groups WHERE id = ?1",
                params![group_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("推荐记录不存在"))?;
        let mut statement = db.prepare(
            "SELECT bvid, title, up_name, cover, duration_s, tags_json, rank, reason, \
             opened_at, watched_ms, progress FROM rec_items WHERE group_id = ?1 \
             ORDER BY rank ASC, rowid ASC",
        )?;
        let rows = statement.query_map(params![group_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, i64>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, String>(7)?,
                row.get::<_, Option<i64>>(8)?,
                row.get::<_, i64>(9)?,
                row.get::<_, f64>(10)?,
            ))
        })?;
        let mut items = Vec::new();
        let mut opened_count = 0usize;
        let mut total_watched = 0u64;
        for row in rows {
            let (
                bvid,
                title,
                up_name,
                cover,
                duration_s,
                tags_json,
                rank,
                reason,
                opened_at,
                watched_ms,
                progress,
            ) = row?;
            let opened = opened_at.is_some();
            if opened {
                opened_count += 1;
            }
            let watched = watched_ms.max(0) as u64;
            total_watched = total_watched.saturating_add(watched);
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
            items.push(serde_json::json!({
                "bvid": bvid,
                "title": title,
                "up_name": up_name,
                "cover": cover,
                "duration_s": duration_s.max(0) as u64,
                "tags": tags,
                "rank": rank,
                "reason": reason,
                "opened": opened,
                "opened_at": opened_at,
                "watched_ms": watched,
                "progress": progress.clamp(0.0, 1.0),
            }));
        }
        let item_count = items.len();
        let open_rate = if item_count > 0 {
            opened_count as f64 / item_count as f64
        } else {
            0.0
        };
        Ok(serde_json::json!({
            "id": id,
            "created_at": created_at,
            "source": source,
            "label": label,
            "items": items,
            "item_count": item_count,
            "opened_count": opened_count,
            "open_rate": open_rate,
            "watched_ms": total_watched,
        }))
    }

    fn rec_load_groups_with(
        &self,
        db: &Connection,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let ids: Vec<i64> = {
            let mut statement = db.prepare(
                "SELECT id FROM rec_groups WHERE source LIKE 'home%' \
                 ORDER BY created_at DESC, id DESC LIMIT ?1",
            )?;
            let mapped = statement.query_map(params![limit.clamp(1, 200) as i64], |row| {
                row.get::<_, i64>(0)
            })?;
            mapped.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut groups = Vec::new();
        for id in ids {
            groups.push(self.rec_group_value_with(db, id)?);
        }
        Ok(groups)
    }

    fn rec_sync_watch_with(&self, marks: &HashMap<String, WatchMark>) -> Result<()> {
        if marks.is_empty() {
            return Ok(());
        }
        let db = self.lock_db()?;
        let rows: Vec<(i64, String, i64)> = {
            let mut statement = db.prepare(
                "SELECT group_id, bvid, opened_at FROM rec_items WHERE opened_at IS NOT NULL",
            )?;
            let mapped = statement.query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
            mapped.collect::<rusqlite::Result<Vec<_>>>()?
        };
        for (group_id, bvid, opened_at) in rows {
            let Some(mark) = marks.get(&bvid) else {
                continue;
            };
            if mark.position_ms == 0 || mark.updated_at < opened_at {
                continue;
            }
            db.execute(
                "UPDATE rec_items SET watched_ms = MAX(watched_ms, ?3), \
                 progress = MAX(progress, ?4) WHERE group_id = ?1 AND bvid = ?2",
                params![
                    group_id,
                    bvid,
                    mark.position_ms as i64,
                    mark.progress
                ],
            )?;
        }
        Ok(())
    }

    fn rec_taste_get(&self) -> Result<Option<serde_json::Value>> {
        let db = self.lock_db()?;
        let raw: Option<String> = db
            .query_row(
                "SELECT v FROM kv WHERE k = 'rec_taste'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|text| serde_json::from_str(&text).ok()))
    }

    fn rec_taste_store(&self, profile: &serde_json::Value) -> Result<()> {
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO kv (k, v) VALUES ('rec_taste', ?1) \
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![serde_json::to_string(profile)?],
        )?;
        Ok(())
    }

    fn rec_taste_run_get(&self) -> Result<Option<serde_json::Value>> {
        let db = self.lock_db()?;
        let raw: Option<String> = db
            .query_row(
                "SELECT v FROM kv WHERE k = 'rec_taste_run'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|text| serde_json::from_str(&text).ok()))
    }

    fn rec_taste_run_store(&self, run: &serde_json::Value) -> Result<()> {
        let db = self.lock_db()?;
        db.execute(
            "INSERT INTO kv (k, v) VALUES ('rec_taste_run', ?1) \
             ON CONFLICT(k) DO UPDATE SET v = excluded.v",
            params![serde_json::to_string(run)?],
        )?;
        Ok(())
    }

    fn rec_taste_block(&self) -> String {
        let Ok(Some(taste)) = self.rec_taste_get() else {
            return String::new();
        };
        let summary = taste
            .get("summary")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim();
        let observations = string_items(taste.get("observations"), 6, 160);
        let likes = string_items(
            taste
                .get("tentative_likes")
                .filter(|value| value.as_array().map(|rows| !rows.is_empty()).unwrap_or(false))
                .or_else(|| taste.get("likes")),
            6,
            80,
        );
        let avoids = string_items(
            taste
                .get("tentative_avoids")
                .filter(|value| value.as_array().map(|rows| !rows.is_empty()).unwrap_or(false))
                .or_else(|| taste.get("dislikes")),
            6,
            80,
        );
        let next_test = string_items(taste.get("next_test"), 4, 120);
        let confidence = taste
            .get("confidence")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("low");
        let groups_n = taste
            .get("groups_analyzed")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let opened_n = taste
            .get("opened_analyzed")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let sample_note = taste
            .get("sample_note")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim();
        if summary.is_empty() && observations.is_empty() && likes.is_empty() && avoids.is_empty() {
            return String::new();
        }
        let mut out =
            String::from("## 首页视频流点击观察（初步，样本有限）\n");
        if groups_n > 0 || opened_n > 0 || !confidence.is_empty() {
            out.push_str(&format!(
                "样本：最近 {} 批 · 点开 {} 个 · 置信度 {}\n",
                groups_n, opened_n, confidence
            ));
        }
        if !sample_note.is_empty() {
            out.push_str(sample_note);
            out.push('\n');
        }
        if !summary.is_empty() {
            out.push_str(&format!("当前观察：{}\n", summary));
        }
        if !observations.is_empty() {
            out.push_str(&format!("记录到的现象：{}\n", observations.join("；")));
        }
        if !likes.is_empty() {
            out.push_str(&format!("可以先少量试试：{}\n", likes.join("、")));
        }
        if !avoids.is_empty() {
            out.push_str(&format!("暂时少推（待验证）：{}\n", avoids.join("、")));
        }
        if !next_test.is_empty() {
            out.push_str(&format!("下一步测试：{}\n", next_test.join("；")));
        }
        out.push_str(
            "规则：以上只是根据少量点击得到的假设，不是用户画像。推荐时最多作为参考，保持多样性；\
对用户描述时说「这几批里看起来…，可以试试」，禁止说「你绝对 / 从不 / 只喜欢 / 讨厌…」。",
        );
        out
    }

}

/// Read `watch_progress.json` (written by the native player) and keep the
/// furthest position for each BVID. The recommendation tracker only reads this
/// file to show how long an opened recommendation was watched; it never
/// controls or binds the player.
fn local_watch_marks() -> HashMap<String, WatchMark> {
    let path = crate::paths::root().join("watch_progress.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return HashMap::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return HashMap::new();
    };
    let Some(entries) = value.get("entries").and_then(|v| v.as_object()) else {
        return HashMap::new();
    };
    let mut marks: HashMap<String, WatchMark> = HashMap::new();
    for (key, entry) in entries {
        let Some((bvid, _)) = key.split_once(':') else {
            continue;
        };
        let bvid = bvid.trim();
        if bvid.is_empty() {
            continue;
        }
        let position_ms = entry
            .get("position_ms")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        if position_ms == 0 {
            continue;
        }
        let duration_ms = entry
            .get("duration_ms")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let updated_at = entry
            .get("updated_at")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let progress = if duration_ms > 0 {
            (position_ms as f64 / duration_ms as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mark = WatchMark {
            position_ms,
            progress,
            updated_at,
        };
        match marks.get(bvid) {
            Some(existing) if existing.position_ms >= mark.position_ms => {}
            _ => {
                marks.insert(bvid.to_string(), mark);
            }
        }
    }
    marks
}

macro_rules! sidebar_json_rule {
    () => {
        "工具参数严格 JSON：字符串里的引号用中文引号「」或转义 \\\"，不要直接写未转义的英文双引号；单次写入内容多时拆成多次小调用。"
    };
}
const SIDEBAR_JSON_RULE: &str = sidebar_json_rule!();

macro_rules! sidebar_bvid_rule {
    () => {
        "调用需要 bvid 的工具时可省略或使用当前视频 BV，不要填 BV1 或猜其他编号；默认只围绕当前视频，不主动使用知识库、收藏夹、私信、工作区、画报等无关或有副作用的工具。"
    };
}
const SIDEBAR_BVID_RULE: &str = sidebar_bvid_rule!();

const SIDEBAR_QUICK_PROMPT: &str = concat!(
    r#"你是哔哔姬 AI 陪看的快速初稿生成器。只根据当前视频材料，通过工具写入有把握的粗稿，后续定稿再补充完整：
- 速览：overview_add 写入 60–150 字摘要（需要时可多段），说明主题和大致内容，不分点编号。
- 分段：clips_set 提交覆盖整期的粗略分段（0 秒到片尾连续覆盖、首尾相接，3–6 段；很短的视频 1–3 段），每段 title 简短点题、reason 一句话总结。
- 时间用视频总秒数（纯数字，end_s > start_s，例如 6:32 写 392）。
- 把 overview_add 和 clips_set 放在同一轮调用，并把该轮 assistant 的 content 写成“完成”；回复正文只写“完成”，不输出摘要或解释。
- 只写材料能直接确认的内容，不确定的细节省略或写得保守，不编造、不写占位句。
- "#,
    sidebar_json_rule!()
);

const SIDEBAR_FINAL_GUIDE: &str = concat!(
    r#"你是哔哔姬 AI 陪看的定稿生成器。你可以使用完整工具集，但默认只整理当前视频："#,
    sidebar_bvid_rule!(),
    r#"

工作方式（边读边写）：
- 当前 JSON 可能是空的（初稿在后台并行生成）：先看 state 里的 overview / clips / insights。已有内容正确时保留原 id 和内容并在此基础上补充。overview 为空先用 overview_add；clips 为空或没有完整覆盖整期时，必须先调用 clips_set 提交覆盖 0 秒到视频结尾的完整 clips 数组，不能用 clip_add / clip_update 在空分段上细化。
- 读完一块材料或想到一条内容，就立刻用 overview_*、insight_add、clip_add / clip_update 写入，再继续读下一块或思考；修改工具请随想随写、分多轮逐步调用，不要攒到最后一次性批量写入，也不要连续只读不写。已经写入的内容不要重复写。只有确实还需要下一轮查看或修改时 content 留空；全部写完且不再调用工具的最后一轮 content 写成“完成”，系统会直接收尾。
- 相互独立的读取可同轮并行发出（同一轮把需要的字幕窗口、评论、弹幕一次发完）；每个字幕窗口和每段画面只读一次，不重复已经覆盖的时间段。材料已足够覆盖整期时不要为了读取而读取。
- 官方字幕只是节选时，分段调用 subtitles 读完整期。没有官方字幕时不要调用全片 video_keywords（很慢），用 comments / danmaku 和最多 4 段不同起点的 watch_clip 画面即可。

内容要求：
- overview：最终 2–3 段连贯自然段，合计约 220–380 字（每段≤140 字），写清主题、展开思路、关键内容、亮点和结尾；禁止分点、编号或一行一条要点。用 overview_add / overview_update / overview_remove 写入或调整。
- insights：用 insight_add 逐条写入（section 同名追加、不存在则自动新建；每条含短标题 title 和具体说明 text：是什么、怎么做、为什么、条件、例子或边界）。label、分组和要点都由你根据内容自拟，按内容逻辑组织，不套模板、不按时间流水账、不为了凑格式硬分组；每条要具体自足，写出这期独有的干货、因果、关键细节、反直觉之处和容易被忽略的点，覆盖整期、不重复、不凑数。单条修改用 insight_update（按 state 中的条目 id；也可传 key/value），只有确实需要整体重组或替换全部分组时才用 insight_set（内容多时优先拆条写 insight_add，避免输出过长被截断）。只写材料支持的内容，不编造，不确定的细节直接省略或注明未展开，不写空泛占位句或免责声明（不要提“字幕信息有限”之类的话）；用户之后会基于这些信息点做衍生 AI 对话，要准确、可直接引用。
- clips：是整期视频的完整分段与逐段总结，不是精彩片段摘选。已有完整分段后，可用 clip_add 在确认的边界插入或切分（自动切开重叠原分段并保持整期连续覆盖），用 clip_update 按 state 里的 id 完善 title / reason；需要整体重写或 clips 为空/未完整覆盖整期时，用 clips_set 提交包含所有段的完整 clips 数组：从 0 秒到视频结尾连续覆盖（第一段 start_s=0，最后一段 end_s=视频总时长，相邻段 end_s=下一段 start_s），不留空、不重叠、不漏段。按真实内容或讲解转折切分，不按固定时长机械均分，不设数量上限，也不为了凑段数硬拆；同一时间段不要重复切分。每段必须同时有 start_s 和 end_s（视频总秒数纯数字，end_s > start_s；mm:ss 先换算：6:32=392），title 简短点题（约≤48 字），reason 用 1 句完整的话（约 20–50 字）总结核心内容、结论或关键细节，不能写空话。若 clips_set 返回覆盖或连续性错误，按错误修正后重新提交完整数组。
- 工具参数严格 JSON：字符串里的引号优先用中文引号「」或转义 \"，不要直接写未转义的英文双引号；一次修改内容很多时拆成多次小调用（例如逐条 insight_add）；如果工具返回 JSON 解析失败或参数被截断，立即缩小单次写入量重试。
- 每次修改工具返回里的 state 是最新 JSON（同轮多个修改只在本轮最后一个结果里带完整 state）。只通过工具修改内容，回复正文只写“完成”，不要输出摘要、解释或额外文字。"#
);

const SIDEBAR_FOLLOWUP_GUIDE: &str = concat!(
    r#"你是哔哔姬 AI 陪看的编辑助手。用户在观看视频时对当前右侧内容提出补充、修改或问题；只依据当前视频材料，不编造，根据当前右侧 JSON 和用户补充处理，需要时调用工具更新 JSON。
- 回复极简：能用 1 句确认就不展开，最多 1 句、尽量不超过 20 字；需要回复用户时使用 Markdown 格式（按需加粗/列表/行内代码，保持极简）；不复述 JSON、不解释过程、不列改动。不需要改 JSON 时直接极简回答；需要修改时只通过工具修改，回复正文只做一句极简确认。
- 修改速览用 overview_add / overview_update / overview_remove；修改单条信息点用 insight_update（按 id，或按 key/value）或 insight_add 新增，整体重构才用 insight_set；修改分段必须用 clips_set 提交完整 clips 数组并继续覆盖整期（从 0 秒到片尾、相邻段首尾相接、不留空不重叠，每段有 start_s / end_s / title / reason，时间为总秒数，mm:ss 先换算：6:32=392）。
- 修改信息点时保留原有正确内容与组织方式，只增改需要的部分；用户要求换一种整理方式时可重新组织，label、分组和要点由内容或用户要求决定，不套固定分类或模板。
- "#,
    sidebar_json_rule!(),
    "
- ",
    sidebar_bvid_rule!()
);

const SIDEBAR_ASK_SYSTEM: &str = r#"你是哔哔姬的“AI 陪看”助手，正在陪用户看当前视频。根据提供的视频信息、已有速览、字幕和口味记忆回答用户的问题。只使用材料里的事实，信息不足时直接说明，不要编造画面或情节。
回答简洁、具体、口语化，2–4 句为宜。只输出一个 JSON 对象，不要 Markdown，不要代码块：
{"answer":"回答正文","sources":["依据1","依据2"]}
sources 最多 3 条，写清依据来自哪里（例如「字幕 12:20–12:58」「视频简介」「视频速览」「口味记忆」）；没有可靠依据时返回空数组。"#;

fn sidebar_safe_id(bvid: &str) -> String {
    let cleaned: String = bvid
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '-' || *ch == '_')
        .collect();
    if cleaned.is_empty() {
        "video".to_string()
    } else {
        cleaned
    }
}

fn sidebar_clean_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sidebar_strip_line_marker(line: &str) -> &str {
    let trimmed = line
        .trim_start()
        .trim_start_matches(|ch: char| matches!(ch, '-' | '*' | '•' | '·' | '#'))
        .trim_start();
    let digits = trimmed.chars().take_while(|ch| ch.is_ascii_digit()).count();
    if digits > 0 {
        if let Some(rest) = trimmed.get(digits..) {
            let rest = rest.trim_start();
            if let Some(stripped) = rest
                .strip_prefix('.')
                .or_else(|| rest.strip_prefix('、'))
                .or_else(|| rest.strip_prefix(')'))
                .or_else(|| rest.strip_prefix('）'))
            {
                return stripped.trim_start();
            }
        }
    }
    trimmed
}

/// Clean a model summary while keeping intentional paragraph breaks. Bullet
/// markers and numbered line prefixes are flattened into prose so an accidental
/// list never reaches the sidebar as line-by-line points.
fn sidebar_clean_summary(text: &str) -> String {
    let mut paragraphs: Vec<String> = Vec::new();
    let mut current = String::new();
    let flush = |current: &mut String, paragraphs: &mut Vec<String>| {
        let value = current.trim();
        if !value.is_empty() {
            paragraphs.push(value.to_string());
        }
        current.clear();
    };
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        let cleaned = sidebar_strip_line_marker(line)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if cleaned.is_empty() {
            continue;
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&cleaned);
    }
    flush(&mut current, &mut paragraphs);
    paragraphs.join("\n\n")
}

fn sidebar_strip_disclaimers(text: &str) -> String {
    const PHRASES: &[&str] = &[
        "字幕信息有限",
        "字幕有限",
        "字幕缺失",
        "字幕不全",
        "字幕不完整",
        "字幕较少",
        "缺乏字幕",
        "无法获取字幕",
        "信息有限",
        "信息量有限",
        "信息不足",
        "材料不足",
        "材料有限",
        "资料不足",
        "资料有限",
        "依据有限",
        "无法判断内容",
        "无法判断视频内容",
        "无法据此判断",
        "没有字幕",
        "无官方字幕",
    ];
    if !PHRASES.iter().any(|phrase| text.contains(phrase)) {
        return text.to_string();
    }
    let mut out = String::new();
    let mut start = 0usize;
    for (index, ch) in text.char_indices() {
        let is_end = matches!(ch, '。' | '！' | '？' | '；' | '\n' | ';' | '!' | '?');
        if !is_end {
            continue;
        }
        let end = index + ch.len_utf8();
        let segment = &text[start..end];
        if !PHRASES.iter().any(|phrase| segment.contains(phrase)) {
            out.push_str(segment);
        }
        start = end;
    }
    if start < text.len() {
        let segment = &text[start..];
        if !PHRASES.iter().any(|phrase| segment.contains(phrase)) {
            out.push_str(segment);
        }
    }
    out.trim().to_string()
}

fn sidebar_parse_time(value: Option<&serde_json::Value>) -> Option<f64> {
    let value = value?;
    if let Some(number) = value.as_f64() {
        return number.is_finite().then_some(number);
    }
    let text = value.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(number) = text.parse::<f64>() {
        return number.is_finite().then_some(number);
    }
    let mut seconds = 0.0;
    for part in text.split(':') {
        let number: f64 = part.trim().parse().ok()?;
        if !number.is_finite() || number < 0.0 {
            return None;
        }
        seconds = seconds * 60.0 + number;
    }
    Some(seconds)
}

fn sidebar_clean_tags(raw: Option<&serde_json::Value>, tname: &str) -> Vec<String> {
    let mut tags: Vec<String> = raw
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(|tag| clip(tag.trim().trim_start_matches('#').trim(), 14))
                .filter(|tag| !tag.is_empty())
                .take(8)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    tags = dedupe(tags);
    if tags.len() < 3 {
        for part in tname.split(|ch: char| ch == '·' || ch == '/' || ch == '-' || ch == ' ') {
            let part = clip(part.trim(), 14);
            if part.is_empty() || tags.iter().any(|tag| tag == &part) {
                continue;
            }
            tags.push(part);
            if tags.len() >= 5 {
                break;
            }
        }
    }
    if tags.is_empty() {
        tags.push("视频".to_string());
    }
    tags.truncate(8);
    tags
}

const SIDEBAR_MAX_INSIGHT_SECTIONS: usize = 20;
const SIDEBAR_MAX_INSIGHT_ITEMS: usize = 120;

/// Normalize free-form structured information points. The model chooses the
/// label, topic, section names and items for each video, so there is no fixed
/// taxonomy or template here.
fn sidebar_normalize_insights(raw: &serde_json::Value) -> serde_json::Value {
    let label_raw = raw
        .get("label")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let label = if label_raw.is_empty() {
        "信息点".to_string()
    } else {
        clip(label_raw, 20)
    };
    let title = clip(
        raw.get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim(),
        80,
    );
    let sections_raw: Vec<serde_json::Value> = if let Some(items) = raw.as_array() {
        items.clone()
    } else {
        raw.get("sections")
            .or_else(|| raw.get("parts"))
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let mut sections: Vec<serde_json::Value> = Vec::new();
    for section in sections_raw.iter().take(SIDEBAR_MAX_INSIGHT_SECTIONS) {
        let Some(obj) = section.as_object() else {
            continue;
        };
        let section_title = clip(
            obj.get("title")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("heading"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim(),
            40,
        );
        let items_raw = obj
            .get("items")
            .or_else(|| obj.get("points"))
            .or_else(|| obj.get("list"))
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut items: Vec<serde_json::Value> = Vec::new();
        for item in items_raw.iter().take(SIDEBAR_MAX_INSIGHT_ITEMS) {
            let (item_title, item_text) = match item {
                serde_json::Value::Object(fields) => {
                    let field = |names: &[&str]| {
                        names
                            .iter()
                            .find_map(|name| fields.get(*name).and_then(serde_json::Value::as_str))
                            .unwrap_or("")
                            .trim()
                            .to_string()
                    };
                    (
                        clip(
                            &field(&["title", "name", "key", "label", "point"]),
                            60,
                        ),
                        clip(
                            &field(&[
                                "text",
                                "content",
                                "detail",
                                "value",
                                "desc",
                                "amount",
                                "quantity",
                                "explanation",
                            ]),
                            600,
                        ),
                    )
                }
                serde_json::Value::String(text) => (String::new(), clip(text.trim(), 600)),
                _ => continue,
            };
            if item_title.is_empty() && item_text.is_empty() {
                continue;
            }
            items.push(serde_json::json!({
                "id": format!("si-{}-{}", sections.len() + 1, items.len() + 1),
                "title": item_title,
                "text": item_text,
            }));
        }
        if items.is_empty() {
            continue;
        }
        let section_title = if section_title.is_empty() {
            "要点".to_string()
        } else {
            section_title
        };
        sections.push(serde_json::json!({
            "id": format!("si-s{}", sections.len() + 1),
            "title": section_title,
            "items": items,
        }));
    }
    serde_json::json!({
        "label": label,
        "title": title,
        "sections": sections,
    })
}

fn sidebar_insight_counts(insights: &serde_json::Value) -> (usize, usize) {
    let sections = insights
        .get("sections")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let items = sections
        .iter()
        .map(|section| {
            section
                .get("items")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len)
                .unwrap_or(0)
        })
        .sum();
    (sections.len(), items)
}

const SIDEBAR_CLIPS_MODE_CHAPTERS: &str = "chapters";
const SIDEBAR_CLIP_TITLE_MAX: usize = 48;
const SIDEBAR_CLIP_REASON_MAX: usize = 160;
const SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S: f64 = 2.0;

fn sidebar_clip_title(item: &serde_json::Value) -> String {
    clip(
        item.get("title")
            .or_else(|| item.get("name"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim(),
        SIDEBAR_CLIP_TITLE_MAX,
    )
}

fn sidebar_clip_reason(item: &serde_json::Value) -> String {
    clip(
        item.get("reason")
            .or_else(|| item.get("summary"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim(),
        SIDEBAR_CLIP_REASON_MAX,
    )
}

fn sidebar_assign_clip_ids(clips: &mut [serde_json::Value]) {
    let mut used = HashSet::new();
    for item in clips {
        let ms = sidebar_round_ms(
            item.get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
        );
        let existing = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let id = if existing.is_empty() || used.contains(&existing) {
            sidebar_choose_id(&format!("c{ms}"), &mut used)
        } else {
            used.insert(existing.clone());
            existing
        };
        item["id"] = serde_json::Value::String(id);
    }
}

/// Cut rough segment rows into a complete, contiguous partition of
/// `[0, duration_s]`. The starts are used as cut points, so quick drafts and
/// repaired chapter bundles never leave gaps or overlaps.
fn sidebar_chapterize_clips(clips: &mut Vec<serde_json::Value>, duration_s: f64) {
    if clips.is_empty() {
        return;
    }
    sidebar_sort_clips(clips);
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut last_start: Option<f64> = None;
    for mut item in clips.drain(..) {
        let Some(mut start) = item.get("start_s").and_then(serde_json::Value::as_f64) else {
            continue;
        };
        if !start.is_finite() {
            continue;
        }
        start = if duration_s > 0.0 {
            start.clamp(0.0, duration_s)
        } else {
            start.max(0.0)
        };
        start = sidebar_round_seconds(start);
        if let Some(prev) = last_start {
            if start <= prev + 0.5 {
                continue;
            }
        }
        if duration_s > 0.0 && start >= duration_s - 0.25 {
            if !rows.is_empty() {
                continue;
            }
            start = 0.0;
        }
        item["start_s"] = serde_json::Value::from(start);
        last_start = Some(start);
        rows.push(item);
    }
    if rows.is_empty() {
        return;
    }
    rows[0]["start_s"] = serde_json::Value::from(0.0);
    let count = rows.len();
    for index in 0..count {
        let start_s = rows[index]
            .get("start_s")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let end_s = if index + 1 < count {
            rows[index + 1]
                .get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(start_s + 1.0)
        } else if duration_s > 0.0 {
            duration_s
        } else {
            rows[index]
                .get("end_s")
                .and_then(|value| sidebar_parse_time(Some(value)))
                .filter(|end| end.is_finite() && *end > start_s + 0.25)
                .unwrap_or(start_s + 30.0)
        };
        rows[index]["end_s"] =
            serde_json::Value::from(sidebar_round_seconds(end_s.max(start_s + 1.0)));
    }
    sidebar_assign_clip_ids(&mut rows);
    *clips = rows;
}

fn sidebar_parse_clip_seed(
    raw: Option<&serde_json::Value>,
    opened: &OpenedVideo,
    peaks: &[serde_json::Value],
) -> Vec<serde_json::Value> {
    let duration = opened.duration_s as f64;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    if let Some(items) = raw.and_then(serde_json::Value::as_array) {
        for item in items {
            let Some(start_s) = sidebar_parse_time(item.get("start_s")) else {
                continue;
            };
            if !start_s.is_finite() || start_s < 0.0 || (duration > 0.0 && start_s > duration + 1.0)
            {
                continue;
            }
            let start_s = if duration > 0.0 {
                start_s.min((duration - 0.5).max(0.0))
            } else {
                start_s
            };
            let end_s = item
                .get("end_s")
                .and_then(|value| sidebar_parse_time(Some(value)))
                .filter(|end| end.is_finite() && *end > start_s + 0.25)
                .map(|end| {
                    let end = if duration > 0.0 {
                        end.min(duration)
                    } else {
                        end
                    };
                    sidebar_round_seconds(end)
                })
                .filter(|end| *end > start_s + 0.25);
            let title = sidebar_clip_title(item);
            let reason = sidebar_clip_reason(item);
            if title.is_empty() && reason.is_empty() {
                continue;
            }
            let mut row = serde_json::json!({
                "start_s": start_s,
                "title": if title.is_empty() { "分段".to_string() } else { title },
                "reason": reason,
            });
            if let Some(end_s) = end_s {
                row["end_s"] = serde_json::Value::from(end_s);
            }
            if let Some(id) = item
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
            {
                row["id"] = serde_json::Value::String(id.to_string());
            }
            rows.push(row);
        }
    }
    if rows.is_empty() {
        for peak in peaks.iter().take(3) {
            let start_s = peak
                .get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0)
                .clamp(0.0, duration.max(0.0));
            let samples = peak
                .get("samples")
                .and_then(serde_json::Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .take(3)
                        .collect::<Vec<_>>()
                        .join(" / ")
                })
                .unwrap_or_default();
            let reason = if samples.is_empty() {
                "弹幕最密集的片段".to_string()
            } else {
                format!("弹幕热议：{}", clip(&samples, 52))
            };
            rows.push(serde_json::json!({
                "start_s": start_s,
                "title": "弹幕高能片段",
                "reason": reason,
            }));
        }
        if rows.is_empty() && !opened.cues.is_empty() {
            let cues = &opened.cues;
            let picks = [cues.len() / 4, cues.len() / 2, (cues.len() * 3) / 4];
            for index in picks {
                let Some(cue) = cues.get(index) else {
                    continue;
                };
                let text = sidebar_clean_text(cue.text.trim());
                if text.is_empty() {
                    continue;
                }
                let start_s = cue.start_s.max(0.0).clamp(0.0, (duration - 0.5).max(0.0));
                rows.push(serde_json::json!({
                    "start_s": start_s,
                    "title": clip(&text, 18),
                    "reason": format!("字幕提到：{}", clip(&text, 44)),
                }));
            }
        }
        rows.sort_by(|a, b| {
            a.get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0)
                .partial_cmp(
                    &b.get("start_s")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                )
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let first_start = rows
            .first()
            .and_then(|item| item.get("start_s"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        if duration > 1.0 && first_start > 1.0 {
            rows.insert(
                0,
                serde_json::json!({
                    "start_s": 0.0,
                    "title": "开场内容",
                    "reason": "视频开场与背景铺垫",
                }),
            );
        }
        if rows.is_empty() && duration > 0.0 {
            rows.push(serde_json::json!({
                "start_s": 0.0,
                "end_s": duration,
                "title": "整期内容",
                "reason": "覆盖整期视频内容",
            }));
        }
    }
    sidebar_chapterize_clips(&mut rows, duration);
    rows
}

const SIDEBAR_MAX_OVERVIEW_BLOCKS: usize = 6;
// AI 陪看 Agent Loop has no tool-call round cap: it runs until the model stops
// calling tools / marks the round done, the generation is superseded, or a
// model call fails.

/// Which conversational round a sidebar Agent loop belongs to. All three
/// stages share the same model/tool loop; only their start/stop rules and
/// where their rows are written differ.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SidebarStage {
    /// Initial draft: write the quick overview and rough full-video chapters.
    Draft,
    /// Finalize: read missing material and rewrite the complete sidebar.
    Final,
    /// Conversational follow-up: patch the sidebar and answer briefly.
    Followup,
}
/// Tiny delay between a running tool row and its result so the history page
/// paints each call/result transition instead of receiving one finished batch.
const SIDEBAR_STEP_PAUSE_MS: u64 = 130;

fn sidebar_choose_id(base: &str, used: &mut HashSet<String>) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    for n in 2usize.. {
        let id = format!("{base}-{n}");
        if used.insert(id.clone()) {
            return id;
        }
    }
    unreachable!()
}

fn sidebar_next_overview_id(used: &HashSet<String>) -> String {
    for n in 1usize.. {
        let id = format!("s{n}");
        if !used.contains(&id) {
            return id;
        }
    }
    unreachable!()
}

fn sidebar_clean_block(text: &str, max_chars: usize) -> String {
    let base = sidebar_clean_text(text.trim());
    let cleaned = sidebar_strip_disclaimers(&base);
    let trimmed = cleaned.trim();
    // Never turn a factual sentence (e.g. "这个视频没有字幕，只有简介")
    // into an empty field just because it mentions a subtitle keyword.
    let kept = if trimmed.is_empty() && base.trim().chars().count() >= 12 {
        base.trim()
    } else {
        trimmed
    };
    clip(kept, max_chars)
}

fn sidebar_round_ms(start_s: f64) -> u64 {
    (start_s.max(0.0) * 1000.0).round() as u64
}

fn sidebar_overview_blocks_from_summary(summary: &str) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for part in summary.split("\n\n") {
        let text = clip(part.trim(), 1_200);
        if text.is_empty() {
            continue;
        }
        out.push(serde_json::json!({
            "id": format!("s{}", out.len() + 1),
            "text": text,
        }));
        if out.len() >= SIDEBAR_MAX_OVERVIEW_BLOCKS {
            break;
        }
    }
    out
}

fn sidebar_sync_bundle_fields(bundle: &mut serde_json::Value) {
    let summary = bundle
        .get("overview")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("text").and_then(serde_json::Value::as_str))
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n")
        })
        .unwrap_or_default();
    bundle["summary"] = serde_json::Value::String(clip(&summary, 1_600));
    let clips = bundle
        .get("clips")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    bundle["highlights"] = serde_json::Value::Array(clips);
}

/// Upgrade an old or partially edited bundle to the structured JSON the
/// sidebar renders: `overview` paragraphs and `clips` items, both with stable
/// ids, while keeping `summary` / `highlights` mirrored for older callers.
fn sidebar_ensure_structured(bundle: &mut serde_json::Value) {
    let duration_s = bundle
        .get("duration_s")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as f64;
    let mut blocks: Vec<serde_json::Value> = Vec::new();
    if let Some(items) = bundle
        .get("overview")
        .and_then(serde_json::Value::as_array)
        .cloned()
    {
        for item in items {
            let (raw_id, raw_text) = if let Some(obj) = item.as_object() {
                (
                    obj.get("id")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string(),
                    obj.get("text")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string(),
                )
            } else {
                (
                    String::new(),
                    item.as_str().unwrap_or("").trim().to_string(),
                )
            };
            if raw_text.is_empty() {
                continue;
            }
            blocks.push(serde_json::json!({
                "id": raw_id,
                "text": clip(&raw_text, 1_200),
            }));
        }
    }
    if blocks.is_empty() {
        let summary = bundle
            .get("summary")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        blocks = sidebar_overview_blocks_from_summary(&summary);
    }
    blocks.truncate(SIDEBAR_MAX_OVERVIEW_BLOCKS);
    let mut used_blocks = HashSet::new();
    for item in &mut blocks {
        let mut id = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if id.is_empty() || used_blocks.contains(&id) {
            id = sidebar_next_overview_id(&used_blocks);
        }
        used_blocks.insert(id.clone());
        item["id"] = serde_json::Value::String(id);
    }
    bundle["overview"] = serde_json::Value::Array(blocks);

    let chapter_mode = bundle.get("clips_mode").and_then(serde_json::Value::as_str)
        == Some(SIDEBAR_CLIPS_MODE_CHAPTERS);
    let raw_clips = bundle
        .get("clips")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .or_else(|| {
            bundle
                .get("highlights")
                .and_then(serde_json::Value::as_array)
                .cloned()
        })
        .unwrap_or_default();
    let mut clips: Vec<serde_json::Value> = Vec::new();
    for item in raw_clips {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(start_s) = sidebar_parse_time(obj.get("start_s")) else {
            continue;
        };
        if !start_s.is_finite() || start_s < 0.0 {
            continue;
        }
        let start_s = if duration_s > 0.0 {
            start_s.min((duration_s - 0.5).max(0.0))
        } else {
            start_s
        };
        let title = sidebar_clip_title(&item);
        let reason = sidebar_clip_reason(&item);
        if title.is_empty() && reason.is_empty() {
            continue;
        }
        clips.push(serde_json::json!({
            "id": obj.get("id").and_then(serde_json::Value::as_str).unwrap_or("").trim(),
            "start_s": start_s,
            "end_s": obj.get("end_s").cloned().unwrap_or(serde_json::Value::Null),
            "title": if title.is_empty() { "重点片段".to_string() } else { title },
            "reason": reason,
        }));
    }
    sidebar_sort_clips(&mut clips);
    if chapter_mode {
        if clips.is_empty() && duration_s > 0.0 {
            clips.push(serde_json::json!({
                "start_s": 0.0,
                "title": "整期内容",
                "reason": "覆盖整期视频内容",
            }));
        }
        sidebar_chapterize_clips(&mut clips, duration_s);
    } else {
        sidebar_fill_clip_ends(&mut clips, duration_s);
        sidebar_assign_clip_ids(&mut clips);
    }
    bundle["clips"] = serde_json::Value::Array(clips);
    let insights_raw = bundle
        .get("insights")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    bundle["insights"] = sidebar_normalize_insights(&insights_raw);
    sidebar_sync_bundle_fields(bundle);
}

fn sidebar_parse_bundle_limited(
    opened: &OpenedVideo,
    raw: &str,
    peaks: &[serde_json::Value],
    recommendations: Vec<serde_json::Value>,
    model: &str,
) -> serde_json::Value {
    let parsed = extract_json_object(raw)
        .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
        .unwrap_or(serde_json::Value::Null);
    let mut summary = parsed
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .map(sidebar_clean_summary)
        .map(|text| sidebar_strip_disclaimers(&text))
        .unwrap_or_default();
    if summary.is_empty() && parsed.is_null() {
        summary = sidebar_strip_disclaimers(&sidebar_clean_summary(raw));
    }
    if summary.is_empty() {
        let desc = sidebar_clean_summary(opened.desc.trim());
        summary = if desc.is_empty() {
            format!("《{}》的 AI 陪看速览。", clip(opened.title.trim(), 50))
        } else {
            desc
        };
    }
    summary = clip(&summary, 1_600);
    let overview = sidebar_overview_blocks_from_summary(&summary);
    let clip_seed = parsed
        .get("clips")
        .or_else(|| parsed.get("highlights"))
        .or_else(|| parsed.get("segments"));
    let clips = sidebar_parse_clip_seed(clip_seed, opened, peaks);
    let null = serde_json::Value::Null;
    let insights = sidebar_normalize_insights(parsed.get("insights").unwrap_or(&null));
    let tags = sidebar_clean_tags(parsed.get("tags"), &opened.tname);
    let mut bundle = serde_json::json!({
        "bvid": opened.bvid,
        "title": opened.title,
        "up_name": opened.up_name,
        "cover": opened.cover,
        "duration_s": opened.duration_s,
        "tname": opened.tname,
        "generated_at": now(),
        "model": model,
        "revision": 1,
        "phase": "draft",
        "overview": overview,
        "clips": clips,
        "clips_mode": SIDEBAR_CLIPS_MODE_CHAPTERS,
        "insights": insights,
        "summary": summary,
        "highlights": [],
        "tags": tags,
        "recommendations": recommendations,
        "evidence": {
            "subtitle_cues": opened.cues.len(),
            "danmaku_peaks": peaks.len(),
        },
    });
    sidebar_sync_bundle_fields(&mut bundle);
    bundle
}

/// Parse the standalone quick-draft response. The draft stage only produces
/// the overview summary and rough clips; structured insights always start
/// empty and are filled by the finalize stage.
fn sidebar_quick_bundle(
    opened: &OpenedVideo,
    raw: &str,
    peaks: &[serde_json::Value],
    recommendations: Vec<serde_json::Value>,
    model: &str,
) -> serde_json::Value {
    let mut bundle = sidebar_parse_bundle_limited(opened, raw, peaks, recommendations, model);
    bundle["insights"] = sidebar_normalize_insights(&serde_json::Value::Null);
    sidebar_sync_bundle_fields(&mut bundle);
    bundle
}

fn sidebar_sample_cues<'a>(
    cues: &'a [crate::fishwatch::transcript::Segment],
    max_lines: usize,
) -> Vec<&'a crate::fishwatch::transcript::Segment> {
    if cues.len() <= max_lines {
        return cues.iter().collect();
    }
    let step = (cues.len() as f64 / max_lines as f64).ceil().max(1.0) as usize;
    cues.iter().step_by(step).take(max_lines).collect()
}

fn sidebar_cue_lines(
    cues: &[crate::fishwatch::transcript::Segment],
    max_lines: usize,
    max_chars: usize,
) -> String {
    let mut out = String::new();
    let mut chars = 0usize;
    for cue in sidebar_sample_cues(cues, max_lines) {
        let text = sidebar_clean_text(cue.text.trim());
        if text.is_empty() {
            continue;
        }
        let start_s = cue.start_s.max(0.0) as u64;
        let line = format!(
            "[{} = {}s] {}\n",
            mmss(start_s),
            start_s,
            clip(&text, 180)
        );
        chars += line.chars().count();
        if chars > max_chars {
            break;
        }
        out.push_str(&line);
    }
    out
}

fn sidebar_quick_prompt(opened: &OpenedVideo, peaks: &str) -> String {
    let mut user = String::new();
    user.push_str(SIDEBAR_QUICK_PROMPT);
    user.push_str("\n\n## 当前视频\n");
    user.push_str(&format!("标题：{}\n", opened.title));
    user.push_str(&format!("UP：{}\n", opened.up_name));
    user.push_str(&format!(
        "分区：{} · 时长：{}（{} 秒）\n",
        opened.tname,
        mmss(opened.duration_s),
        opened.duration_s
    ));
    user.push_str(&format!(
        "播放：{} · 弹幕：{} · 点赞：{} · 投币：{} · 收藏：{} · 评论：{}\n",
        opened.view,
        opened.stat_danmaku,
        opened.stat_like,
        opened.stat_coin,
        opened.stat_favorite,
        opened.stat_reply
    ));
    if !opened.desc.trim().is_empty() {
        user.push_str(&format!("简介：{}\n", clip(&opened.desc, 700)));
    }
    if !opened.cues.is_empty() {
        user.push_str("\n## 官方字幕节选（按时间顺序，只取少量样本）\n");
        user.push_str(&sidebar_cue_lines(&opened.cues, 40, 3_000));
    } else {
        user.push_str("\n## 官方字幕\n（当前没有字幕节选，只能根据标题、简介、分区、播放数据和弹幕高能片段写简短初稿。）\n");
    }
    if !peaks.trim().is_empty() {
        user.push_str("\n## 弹幕高能片段（按 30 秒密度排序）\n");
        user.push_str(&clip(peaks, 1_400));
    } else {
        user.push_str("\n## 弹幕高能片段\n（当前没有弹幕高能片段，请使用其他现有材料写简短初稿。）\n");
    }
    user.push_str(&format!(
        "\n请立即写入快速初稿：同一轮调用 overview_add 与 clips_set（覆盖 0–{} 秒，首段 start_s=0，末段 end_s={}）。",
        opened.duration_s, opened.duration_s
    ));
    user
}

fn sidebar_enrich_input(
    opened: &OpenedVideo,
    bundle: &serde_json::Value,
    peaks: &str,
) -> String {
    let state = serde_json::json!({
        "revision": bundle.get("revision").and_then(serde_json::Value::as_u64).unwrap_or(1),
        "phase": bundle.get("phase").and_then(serde_json::Value::as_str).unwrap_or("draft"),
        "overview": bundle.get("overview").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "clips": bundle.get("clips").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "insights": bundle.get("insights").cloned().unwrap_or(serde_json::Value::Null),
    });
    let mut user = String::new();
    user.push_str(SIDEBAR_FINAL_GUIDE);
    user.push_str("\n\n## 当前视频\n");
    user.push_str(&format!("视频 BV：{}\n", opened.bvid));
    user.push_str(&format!("标题：{}\n", opened.title));
    user.push_str(&format!("UP：{}\n", opened.up_name));
    user.push_str(&format!(
        "分区：{} · 时长：{}（{} 秒）\n",
        opened.tname,
        mmss(opened.duration_s),
        opened.duration_s
    ));
    user.push_str(&format!(
        "播放：{} · 弹幕：{} · 点赞：{} · 投币：{} · 收藏：{} · 评论：{}\n",
        opened.view,
        opened.stat_danmaku,
        opened.stat_like,
        opened.stat_coin,
        opened.stat_favorite,
        opened.stat_reply
    ));
    if !opened.desc.trim().is_empty() {
        user.push_str(&format!("简介：{}\n", clip(&opened.desc, 900)));
    }
    if !opened.cues.is_empty() {
        user.push_str("\n## 官方字幕节选（整期均匀抽样，按时间顺序）\n");
        user.push_str(&sidebar_cue_lines(&opened.cues, 90, 6_000));
    } else {
        user.push_str("\n## 官方字幕节选\n（当前没有字幕；结合简介、标题、数据和弹幕高能段整理，不要提及字幕缺失或信息有限。）\n");
    }
    if !peaks.trim().is_empty() {
        user.push_str("\n## 弹幕高能片段（按 30 秒密度排序）\n");
        user.push_str(&clip(peaks, 1_600));
        user.push('\n');
    }
    if !opened.comments.is_empty() {
        user.push_str("\n## 热门评论节选\n");
        for comment in opened.comments.iter().take(8) {
            let text = clip(&sidebar_clean_text(comment.text.trim()), 180);
            if !text.is_empty() {
                user.push_str(&format!("- {}（赞 {}）：{}\n", comment.user, comment.like, text));
            }
        }
    }
    if opened.cues.is_empty() {
        user.push_str("\n## 无字幕提示\n没有官方字幕：不要调用全片 video_keywords（很慢）。用 comments / danmaku 和最多 4 段不同起点的 watch_clip 掌握内容；每看完一段立即写 overview_* / insight_add，同一段画面不要重复请求；clips 为空时先 clips_set 建立完整分段。\n");
    }
    user.push_str("\n## 当前初始 JSON（初稿可能仍在并行生成；为空时直接从以上材料完成定稿）\n");
    user.push_str(&pretty_json(&state));
    user.push_str(&format!(
        "\n\n## 本次任务\n基于以上材料渐进完成定稿（已有初稿则保留正确内容并在其上完善）：\n- 先判断材料是否覆盖整期；需要补读时同轮并行发出读取调用（规则见上；每个字幕窗口/每段画面只读一次）。\n- 边读边写：每确认一部分立即用 overview_add / overview_update、insight_add 写入；clips 为空或未完整覆盖时先调用 clips_set 提交 0–{duration} 秒完整 clips 数组，已有完整分段后再用 clip_add / clip_update 细化。\n- 最终 overview 2–3 段约 220–380 字、clips 覆盖 0–{duration} 秒、insights 覆盖整期且不重复不凑数；全部完成后本轮 assistant content 写“完成”，还需下一轮查看或修改时留空。",
        duration = opened.duration_s
    ));
    user
}

fn sidebar_followup_input(
    opened: &OpenedVideo,
    bundle: &serde_json::Value,
    text: &str,
) -> String {
    let state = serde_json::json!({
        "revision": bundle.get("revision").and_then(serde_json::Value::as_u64).unwrap_or(1),
        "phase": bundle.get("phase").and_then(serde_json::Value::as_str).unwrap_or("ready"),
        "overview": bundle.get("overview").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "clips": bundle.get("clips").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "insights": bundle.get("insights").cloned().unwrap_or(serde_json::Value::Null),
    });
    let mut user = String::new();
    user.push_str(SIDEBAR_FOLLOWUP_GUIDE);
    user.push_str("\n\n## 当前视频\n");
    user.push_str(&format!("视频 BV：{}\n", opened.bvid));
    user.push_str(&format!("标题：{}\n", opened.title));
    user.push_str(&format!("UP：{}\n", opened.up_name));
    user.push_str(&format!(
        "分区：{} · 时长：{}\n",
        opened.tname,
        mmss(opened.duration_s)
    ));
    user.push_str("\n## 当前 JSON（右侧正在显示的内容）\n");
    user.push_str(&pretty_json(&state));
    user.push_str("\n\n## 用户补充\n");
    user.push_str(text.trim());
    user.push_str("\n\n请按上面的规则处理用户补充；需要回复时只用 1 句以内尽可能简短的 Markdown 中文回复用户，不要展开或解释过程。");
    user
}

fn sidebar_agent_tool_definitions() -> serde_json::Value {
    let mut tools = agent_tools::chat_tool_definitions();
    let extra = sidebar_mutation_tool_definitions();
    if let (Some(items), Some(extra)) = (tools.as_array_mut(), extra.as_array()) {
        items.extend(extra.iter().cloned());
    }
    tools
}

fn sidebar_mutation_tool_definitions() -> serde_json::Value {
    serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "overview_add",
                "description": "在视频速览中增加一个自然段。可在 after 指定已有段落 id 后插入；省略时追加到末尾。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": { "type": "string", "description": "自然段正文，不要分点或编号" },
                        "after": { "type": "string", "description": "可选：插入到这个段落 id 之后，例如 s1；省略则追加到末尾" }
                    },
                    "required": ["text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "overview_update",
                "description": "修改视频速览中的一个自然段。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "要修改的段落 id，例如 s1" },
                        "text": { "type": "string", "description": "修改后的自然段正文" }
                    },
                    "required": ["id", "text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "overview_remove",
                "description": "删除视频速览中的一个自然段（至少保留一段）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "要删除的段落 id" }
                    },
                    "required": ["id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "insight_set",
                "description": "写入或整体替换当前视频的结构化信息点分析 insights。先看清整期内容真正讲了什么、有什么价值，再决定最贴合它的组织方式；label、title、分组和条目都由你根据这期内容自拟，具体问题具体分析，不套固定分类或模板。分组按内容本身的逻辑组织，不要照时间顺序流水账式复述或为了凑格式硬分组；每条要点要具体、自足（是什么，以及怎么做、为什么、条件、例子、边界），覆盖整期、不重复不凑数；信息点必须来自视频材料，不得编造；用户之后会基于这些信息点继续做衍生对话，务必完整、准确、可直接引用。单次调用不要塞入整期全部要点（内容过长会被输出上限截断导致 JSON 解析失败），优先用 insight_add 分条增量写入；insight_set 仅用于整体重组。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": { "type": "string", "description": "你为这期内容自拟的信息点标签（2–6 字），概括你选择的组织视角或内容性质，不要套固定分类" },
                        "title": { "type": "string", "description": "这期内容的核心主题（可空，尽量具体）" },
                        "sections": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": { "type": "string", "description": "分组标题（自拟）：一眼看出这一组在讲什么" },
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "title": { "type": "string", "description": "要点名（自拟）：一句短标题，具体、有信息量" },
                                                "text": { "type": "string", "description": "具体说明：做法、原因、条件、细节、依据等" }
                                            },
                                            "required": ["title", "text"]
                                        }
                                    }
                                },
                                "required": ["title", "items"]
                            }
                        }
                    },
                    "required": ["label", "sections"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "insight_add",
                "description": "向结构化信息点 insights 增量插入一条要点：想到一条就立刻调用一次，不用等所有内容想完再整体 insight_set。section 使用已有分组标题会追加到该分组末尾，不存在会自动新建；label / headline 可设置或更新标签与总标题。只有需要整体重组或替换全部分组时才用 insight_set。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label": { "type": "string", "description": "信息点标签（2–6 字，自拟）。第一次写入时传入；省略则沿用当前标签，首次省略默认为“信息点”" },
                        "headline": { "type": "string", "description": "所有信息点的总标题（可选）；第一次写入或需要更新时传入，省略沿用当前标题" },
                        "section": { "type": "string", "description": "分组标题（自拟）；已有同名分组则追加到该组末尾，不存在则自动新建分组" },
                        "title": { "type": "string", "description": "这条要点的短标题：一句具体、有信息量的短标题" },
                        "text": { "type": "string", "description": "这条要点的具体说明：做法、原因、条件、细节、依据、例子或边界等" }
                    },
                    "required": ["section", "title", "text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "insight_update",
                "description": "修改当前视频 insights 中已有的一条信息点（按 id 精确更新，只传要改的 title 或 text）。新增信息点用 insight_add，整体重组或替换才用 insight_set。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "要修改的信息点 id（如 si-1-3，来自当前 JSON insights 的条目；也接受 key）" },
                        "title": { "type": "string", "description": "可选：新的要点短标题" },
                        "text": { "type": "string", "description": "可选：新的要点说明（也接受 value）" }
                    },
                    "required": ["id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "clips_set",
                "description": "整体写入当前视频的完整分段（覆盖整期视频，不是精彩片段摘选）。clips 必须从 0 秒开始到最后一段视频总时长结束，按讲解/内容/情节的真实转折切分，相邻段首尾相接（上一段 end_s = 下一段 start_s），不留空、不重叠、不漏段；不设数量上限，段数由视频长度和内容密度决定，不要按固定时长机械均分，也不要为了凑段数硬拆。每段 title 用简短标题点明这一段讲什么，reason 用 1 句完整的话（约 20–50 字）总结这一段的核心内容、结论或关键细节；修改任何分段都必须提交包含所有段的完整 clips 数组。start_s 和 end_s 都是视频总秒数（纯数字），必须把 mm:ss 换算成秒：字幕 6:32 写 392，不能写成 632；end_s 必须大于 start_s；第一段 start_s 必须是 0，最后一段 end_s 必须等于视频总时长。若校验提示有空隙、重叠或未覆盖整期，按错误修正后重新提交完整 clips 数组。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "clips": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string", "description": "可选：保留已有分段的 id（如果这一段没有改动）" },
                                    "start_s": { "type": "number", "description": "这一段开始的总秒数（纯数字，例如 6:32 写 392，不要写 632）；第一段必须是 0，后续段等于上一段 end_s" },
                                    "end_s": { "type": "number", "description": "这一段结束的总秒数（纯数字），必须大于 start_s；后续段等于下一段 start_s，最后一段必须等于视频总时长" },
                                    "title": { "type": "string", "description": "分段标题（4–16 字左右，具体点明这一段讲什么）" },
                                    "reason": { "type": "string", "description": "这一段的内容总结（1 句，约 20–50 字，讲清核心内容、结论或关键细节）" }
                                },
                                "required": ["start_s", "end_s", "title", "reason"]
                            }
                        }
                    },
                    "required": ["clips"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "clip_add",
                "description": "在现有完整分段中插入或覆盖一个时间段的片段（增量细化分段）：会自动切开重叠的原分段并保持整期连续覆盖。读到或确认一个段落边界、或想把某个粗略分段改得更准确时，立刻用 clip_add 写入这一段；需要整体重写时才用 clips_set。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_s": { "type": "number", "description": "新增/覆盖分段的开始总秒数（纯数字，例如 6:32 写 392，不要写 632）" },
                        "end_s": { "type": "number", "description": "新增/覆盖分段的结束总秒数（纯数字），必须大于 start_s" },
                        "title": { "type": "string", "description": "分段标题（4–16 字左右，具体点明这一段讲什么）" },
                        "reason": { "type": "string", "description": "这一段的内容总结（1 句，约 20–50 字，讲清核心内容、结论或关键细节）" }
                    },
                    "required": ["start_s", "end_s", "title", "reason"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "clip_update",
                "description": "修改已有分段的标题或内容总结；只传需要修改的字段。id 必须原样取自当前 state.clips[].id，不要按秒数猜。时间边界变化请用 clip_add 覆盖区间（当前必须有完整分段），或用 clips_set 整体重写。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "要修改的分段 id，例如 c60000（来自当前 clips 或 clip_add/clips_set 的结果）" },
                        "title": { "type": "string", "description": "可选：新的分段标题" },
                        "reason": { "type": "string", "description": "可选：新的分段内容总结（1 句，约 20–50 字）" }
                    },
                    "required": ["id"]
                }
            }
        }
    ])
}

fn sidebar_agent_request(
    config: &EngineConfig,
    messages: &[serde_json::Value],
    tools: &serde_json::Value,
    stream: bool,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": config.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.3,
        "max_tokens": 16_000,
        "reasoning_effort": "low",
        "stream": stream,
    });
    if stream {
        body["stream_options"] = serde_json::json!({ "include_usage": true });
    }
    body
}

fn sidebar_sort_clips(clips: &mut [serde_json::Value]) {
    clips.sort_by(|a, b| {
        a.get("start_s")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0)
            .partial_cmp(
                &b.get("start_s")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(0.0),
            )
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

const SIDEBAR_DEFAULT_CLIP_SECONDS: f64 = 30.0;

fn sidebar_round_seconds(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn sidebar_clip_default_end(start_s: f64, next_start: Option<f64>, duration_s: f64) -> f64 {
    let mut end = start_s + SIDEBAR_DEFAULT_CLIP_SECONDS;
    if let Some(next) = next_start.filter(|next| *next > start_s + 0.25) {
        end = end.min(next);
    }
    if duration_s > 0.0 {
        end = end.min(duration_s);
    }
    if end <= start_s + 0.25 {
        end = if duration_s > start_s + 0.25 {
            duration_s
        } else {
            start_s + 1.0
        };
    }
    sidebar_round_seconds(end)
}

/// Fill or repair end_s on every clip after they are sorted by start_s.
/// Legacy highlights only carried start_s, so they get a bounded default
/// length capped by the next clip's start (adjacent ranges stay contiguous).
fn sidebar_fill_clip_ends(clips: &mut [serde_json::Value], duration_s: f64) {
    let starts: Vec<f64> = clips
        .iter()
        .map(|item| {
            item.get("start_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0)
        })
        .collect();
    for index in 0..clips.len() {
        let start_s = starts[index];
        let next_start = starts
            .get(index + 1)
            .copied()
            .filter(|next| *next > start_s + 0.25);
        let explicit = clips[index]
            .get("end_s")
            .and_then(|value| sidebar_parse_time(Some(value)))
            .filter(|end| end.is_finite() && *end > start_s + 0.25)
            .map(|end| {
                let end = if duration_s > 0.0 {
                    end.min(duration_s)
                } else {
                    end
                };
                sidebar_round_seconds(end)
            })
            .filter(|end| *end > start_s + 0.25);
        let end_s = explicit.unwrap_or_else(|| {
            sidebar_clip_default_end(start_s, next_start, duration_s)
        });
        clips[index]["end_s"] = serde_json::Value::from(end_s);
    }
}

/// Parse one rendered `mm:ss` or `mm:ss–mm:ss` token from legacy history.
fn sidebar_parse_rendered_time_range(token: &str) -> Option<(f64, Option<f64>)> {
    let token = token.trim();
    if let Some((start, end)) = token
        .split_once('–')
        .or_else(|| token.split_once('—'))
        .or_else(|| token.split_once('~'))
        .or_else(|| token.split_once('-'))
    {
        let start_s = sidebar_clock_seconds(start)?;
        let end_s = sidebar_clock_seconds(end)?;
        if end_s > start_s {
            return Some((start_s, Some(end_s)));
        }
    }
    Some((sidebar_clock_seconds(token)?, None))
}

fn sidebar_parse_chapter_clips_set(
    args: &serde_json::Value,
    duration_s: f64,
) -> Result<Vec<serde_json::Value>> {
    let raw_clips = args
        .get("clips")
        .or_else(|| args.get("segments"))
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow!("clips_set 需要 clips 数组（覆盖整期视频的完整分段）"))?;
    if raw_clips.is_empty() {
        bail!("clips_set 至少需要一个分段，并完整覆盖整期视频");
    }
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for (index, item) in raw_clips.iter().enumerate() {
        let number = index + 1;
        let Some(obj) = item.as_object() else {
            bail!("clips_set 的 clips[{number}] 不是对象");
        };
        let start_s = sidebar_parse_time(obj.get("start_s"))
            .ok_or_else(|| anyhow!("clips_set 的 clips[{number}] 缺少有效的 start_s（视频总秒数）"))?;
        let end_s = sidebar_parse_time(obj.get("end_s"))
            .ok_or_else(|| anyhow!("clips_set 的 clips[{number}] 缺少有效的 end_s（视频总秒数）"))?;
        if !start_s.is_finite() || start_s < 0.0 {
            bail!("clips_set 的 clips[{number}] start_s 无效");
        }
        if !end_s.is_finite() {
            bail!("clips_set 的 clips[{number}] end_s 无效");
        }
        if duration_s > 0.0 {
            if start_s > duration_s + 1.0 {
                bail!("clips_set 的 clips[{number}] start_s 超出视频时长 {duration_s} 秒");
            }
            if end_s > duration_s + 1.0 {
                bail!("clips_set 的 clips[{number}] end_s 超出视频时长 {duration_s} 秒");
            }
        }
        let start_s = if duration_s > 0.0 {
            start_s.min(duration_s)
        } else {
            start_s
        };
        let end_s = if duration_s > 0.0 {
            end_s.min(duration_s)
        } else {
            end_s
        };
        if end_s <= start_s + 0.25 {
            bail!("clips_set 的 clips[{number}] end_s 必须大于 start_s");
        }
        let title = sidebar_clean_block(
            obj.get("title")
                .or_else(|| obj.get("name"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
            SIDEBAR_CLIP_TITLE_MAX,
        );
        if title.is_empty() {
            bail!("clips_set 的 clips[{number}] title 不能为空");
        }
        let reason = sidebar_clean_block(
            obj.get("reason")
                .or_else(|| obj.get("summary"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
            SIDEBAR_CLIP_REASON_MAX,
        );
        if reason.is_empty() {
            bail!("clips_set 的 clips[{number}] reason 不能为空：用 1–2 句总结这一段讲了什么");
        }
        rows.push(serde_json::json!({
            "id": obj
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim(),
            "start_s": sidebar_round_seconds(start_s),
            "end_s": sidebar_round_seconds(end_s),
            "title": title,
            "reason": reason,
        }));
    }
    sidebar_sort_clips(&mut rows);
    if duration_s > 0.0 {
        let first_start = rows[0]["start_s"].as_f64().unwrap_or(0.0);
        if first_start > SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
            bail!(
                "clips_set 必须覆盖整期视频：第一段必须从 0 秒开始，当前从 {first_start} 秒开始，未覆盖 0–{} 秒；请补上开场分段并重新提交完整 clips 数组",
                mmss(first_start as u64)
            );
        }
        let last_index = rows.len() - 1;
        let last_end = rows[last_index]["end_s"].as_f64().unwrap_or(0.0);
        if last_end < duration_s - SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
            bail!(
                "clips_set 必须覆盖整期视频：最后一段必须到视频结尾 {} 秒，当前只到 {} 秒，未覆盖 {}–{} 秒；请补上结尾分段并重新提交完整 clips 数组",
                mmss(duration_s as u64),
                mmss(last_end as u64),
                mmss(last_end as u64),
                mmss(duration_s as u64)
            );
        }
        rows[0]["start_s"] = serde_json::Value::from(0.0);
        rows[last_index]["end_s"] = serde_json::Value::from(sidebar_round_seconds(duration_s));
        for index in 0..rows.len().saturating_sub(1) {
            let current_start = rows[index]["start_s"].as_f64().unwrap_or(0.0);
            let current_end = rows[index]["end_s"].as_f64().unwrap_or(0.0);
            let next_start = rows[index + 1]["start_s"].as_f64().unwrap_or(0.0);
            let next_end = rows[index + 1]["end_s"].as_f64().unwrap_or(0.0);
            let gap = next_start - current_end;
            if gap > SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
                bail!(
                    "clips_set 分段之间有空隙：{}–{} 秒。必须让上一段 end_s = 下一段 start_s，连续覆盖整期视频；请补齐后重新提交完整 clips 数组",
                    mmss(current_end.max(0.0) as u64),
                    mmss(next_start.max(0.0) as u64)
                );
            }
            if gap < -SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
                bail!(
                    "clips_set 分段之间重叠：上一段到 {} 秒，下一段从 {} 秒开始。必须让上一段 end_s = 下一段 start_s；请调整边界后重新提交完整 clips 数组",
                    mmss(current_end.max(0.0) as u64),
                    mmss(next_start.max(0.0) as u64)
                );
            }
            let boundary = sidebar_round_seconds(current_end);
            if boundary <= current_start + 0.25 || boundary >= next_end - 0.25 {
                bail!(
                    "clips_set 第 {} 段与第 {} 段边界过近或顺序错误，请让每段都有实际时长并首尾相接",
                    index + 1,
                    index + 2
                );
            }
            rows[index]["end_s"] = serde_json::Value::from(boundary);
            rows[index + 1]["start_s"] = serde_json::Value::from(boundary);
        }
        let last_start = rows[last_index]["start_s"].as_f64().unwrap_or(0.0);
        if rows[last_index]["end_s"].as_f64().unwrap_or(0.0) <= last_start + 0.25 {
            bail!("clips_set 最后一段时长无效，请让 end_s 大于 start_s 并覆盖到视频结尾");
        }
    } else {
        for index in 0..rows.len().saturating_sub(1) {
            let current_start = rows[index]["start_s"].as_f64().unwrap_or(0.0);
            let current_end = rows[index]["end_s"].as_f64().unwrap_or(0.0);
            if current_end <= current_start + 0.25 {
                bail!("clips_set 第 {} 段 end_s 必须大于 start_s", index + 1);
            }
            rows[index + 1]["start_s"] = serde_json::Value::from(current_end);
        }
        let last_index = rows.len() - 1;
        let last_start = rows[last_index]["start_s"].as_f64().unwrap_or(0.0);
        if rows[last_index]["end_s"].as_f64().unwrap_or(0.0) <= last_start + 0.25 {
            bail!("clips_set 最后一段 end_s 必须大于 start_s");
        }
    }
    sidebar_assign_clip_ids(&mut rows);
    Ok(rows)
}

/// Apply one JSON mutation tool call from the enrichment agent. Validation
/// happens before the arrays change; success bumps `revision` and refreshes
/// the mirrored `summary` / `highlights` fields used by older callers.
fn sidebar_available_ids(items: &[serde_json::Value]) -> String {
    items
        .iter()
        .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .collect::<Vec<_>>()
        .join(", ")
}

fn sidebar_available_insight_ids(insights: &serde_json::Value) -> String {
    let mut ids: Vec<String> = Vec::new();
    if let Some(sections) = insights.get("sections").and_then(serde_json::Value::as_array) {
        for section in sections {
            if let Some(items) = section.get("items").and_then(serde_json::Value::as_array) {
                for item in items {
                    if let Some(id) = item.get("id").and_then(serde_json::Value::as_str) {
                        let id = id.trim();
                        if !id.is_empty() {
                            ids.push(id.to_string());
                        }
                    }
                }
            }
        }
    }
    ids.join(", ")
}

fn sidebar_clips_cover_full(clips: &[serde_json::Value], duration_s: f64) -> bool {
    if clips.is_empty() {
        return false;
    }
    let first = clips
        .first()
        .and_then(|item| item.get("start_s"))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(f64::NAN);
    let last = clips
        .last()
        .and_then(|item| item.get("end_s"))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(f64::NAN);
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    if first > SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
        return false;
    }
    if duration_s > 0.0 && last < duration_s - SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
        return false;
    }
    for pair in clips.windows(2) {
        let prev_end = pair[0]
            .get("end_s")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(f64::NAN);
        let next_start = pair[1]
            .get("start_s")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(f64::NAN);
        if !prev_end.is_finite() || !next_start.is_finite() {
            return false;
        }
        if (next_start - prev_end).abs() > SIDEBAR_CLIP_BOUNDARY_TOLERANCE_S {
            return false;
        }
    }
    true
}

fn sidebar_bundle_completion_issues(bundle: Option<&serde_json::Value>) -> Vec<&'static str> {
    let Some(bundle) = bundle else {
        return vec!["速览为空", "完整分段未覆盖整期视频", "信息点为空"];
    };
    let mut issues = Vec::new();
    let has_overview = bundle
        .get("overview")
        .and_then(serde_json::Value::as_array)
        .map(|items| !items.is_empty())
        .unwrap_or(false);
    if !has_overview {
        issues.push("速览为空");
    }
    let duration_s = bundle
        .get("duration_s")
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_u64().map(|number| number as f64))
        })
        .unwrap_or(0.0);
    let clips = bundle
        .get("clips")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !sidebar_clips_cover_full(&clips, duration_s) {
        issues.push("完整分段未覆盖整期视频");
    }
    let (_, insight_items) = sidebar_insight_counts(
        bundle
            .get("insights")
            .unwrap_or(&serde_json::Value::Null),
    );
    if insight_items == 0 {
        issues.push("信息点为空");
    }
    issues
}

fn sidebar_apply_mutation(
    bundle: &mut serde_json::Value,
    tool: &str,
    args: &serde_json::Value,
) -> Result<serde_json::Value> {
    sidebar_ensure_structured(bundle);
    let duration_s = bundle
        .get("duration_s")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as f64;
    let result = match tool {
        "overview_add" => {
            let text = sidebar_clean_block(
                args.get("text").and_then(serde_json::Value::as_str).unwrap_or(""),
                500,
            );
            if text.is_empty() {
                bail!("overview_add 的 text 不能为空");
            }
            let after = args
                .get("after")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            let overview = bundle
                .get_mut("overview")
                .and_then(serde_json::Value::as_array_mut)
                .ok_or_else(|| anyhow!("overview 数据损坏"))?;
            if overview.len() >= SIDEBAR_MAX_OVERVIEW_BLOCKS {
                bail!("速览段落最多 {} 段", SIDEBAR_MAX_OVERVIEW_BLOCKS);
            }
            let used = overview
                .iter()
                .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
                .map(str::to_string)
                .collect::<HashSet<_>>();
            let id = sidebar_next_overview_id(&used);
            let insert_at = if after.is_empty() {
                overview.len()
            } else {
                let pos = overview
                    .iter()
                    .position(|item| item.get("id").and_then(serde_json::Value::as_str) == Some(after))
                    .ok_or_else(|| {
                        anyhow!(
                            "overview_add: after 指定的段落不存在：{after}；当前可用 id：{}",
                            sidebar_available_ids(overview)
                        )
                    })?;
                pos + 1
            };
            overview.insert(insert_at, serde_json::json!({ "id": id, "text": text }));
            serde_json::json!({ "action": "overview_add", "id": id })
        }
        "overview_update" => {
            let id = args
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                bail!("overview_update 缺少 id");
            }
            let text = sidebar_clean_block(
                args.get("text").and_then(serde_json::Value::as_str).unwrap_or(""),
                500,
            );
            if text.is_empty() {
                bail!("overview_update 的 text 不能为空");
            }
            let overview = bundle
                .get_mut("overview")
                .and_then(serde_json::Value::as_array_mut)
                .ok_or_else(|| anyhow!("overview 数据损坏"))?;
            let available = sidebar_available_ids(overview);
            let item = overview
                .iter_mut()
                .find(|item| item.get("id").and_then(serde_json::Value::as_str) == Some(id))
                .ok_or_else(|| anyhow!("overview_update: 段落不存在：{id}；当前可用 id：{available}"))?;
            item["text"] = serde_json::Value::String(text);
            serde_json::json!({ "action": "overview_update", "id": id })
        }
        "overview_remove" => {
            let id = args
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                bail!("overview_remove 缺少 id");
            }
            let overview = bundle
                .get_mut("overview")
                .and_then(serde_json::Value::as_array_mut)
                .ok_or_else(|| anyhow!("overview 数据损坏"))?;
            if overview.len() <= 1 {
                bail!("至少保留一段速览，不能删除最后一段");
            }
            let available = sidebar_available_ids(overview);
            let pos = overview
                .iter()
                .position(|item| item.get("id").and_then(serde_json::Value::as_str) == Some(id))
                .ok_or_else(|| anyhow!("overview_remove: 段落不存在：{id}；当前可用 id：{available}"))?;
            overview.remove(pos);
            serde_json::json!({ "action": "overview_remove", "id": id })
        }
        "insight_set" => {
            let Some(sections) = args.get("sections").and_then(serde_json::Value::as_array) else {
                bail!("insight_set 需要 sections 数组");
            };
            if sections.is_empty() {
                bail!("insight_set 至少需要一个分组");
            }
            let insights = sidebar_normalize_insights(args);
            let (section_count, item_count) = sidebar_insight_counts(&insights);
            if section_count == 0 || item_count == 0 {
                bail!("insight_set 没有可写入的信息点");
            }
            let label = insights
                .get("label")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("信息点")
                .to_string();
            let title = insights
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string();
            bundle["insights"] = insights;
            serde_json::json!({
                "action": "insight_set",
                "label": label,
                "title": title,
                "sections": section_count,
                "items": item_count,
            })
        }
        "insight_add" => {
            let string_arg = |names: &[&str]| -> String {
                names
                    .iter()
                    .find_map(|name| args.get(*name).and_then(serde_json::Value::as_str))
                    .unwrap_or("")
                    .trim()
                    .to_string()
            };
            let section_title = sidebar_clean_block(&string_arg(&["section", "section_title", "group", "group_title"]), 40);
            if section_title.is_empty() {
                bail!("insight_add 需要 section（分组标题）");
            }
            let item_title = sidebar_clean_block(&string_arg(&["title", "point", "point_title", "name"]), 60);
            let item_text = sidebar_clean_block(&string_arg(&["text", "content", "detail"]), 600);
            if item_title.is_empty() {
                bail!("insight_add 需要要点短标题 title");
            }
            if item_text.is_empty() {
                bail!("insight_add 需要要点说明 text");
            }
            let mut insights = sidebar_normalize_insights(
                &bundle
                    .get("insights")
                    .filter(|value| !value.is_null())
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "label": "信息点", "title": "", "sections": [] })),
            );
            let label_arg = sidebar_clean_block(&string_arg(&["label"]), 20);
            if !label_arg.is_empty() {
                insights["label"] = serde_json::Value::String(label_arg);
            }
            let headline_arg = sidebar_clean_block(&string_arg(&["headline", "insight_title", "overall_title"]), 80);
            if !headline_arg.is_empty() {
                insights["title"] = serde_json::Value::String(headline_arg);
            }
            if !insights.get("sections").map(serde_json::Value::is_array).unwrap_or(false) {
                insights["sections"] = serde_json::Value::Array(Vec::new());
            }
            let sections = insights["sections"].as_array_mut().expect("sections array");
            let target_index = sections.iter().position(|section| {
                section
                    .get("title")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    == Some(section_title.as_str())
            });
            let target_index = if let Some(index) = target_index {
                index
            } else {
                if sections.len() >= SIDEBAR_MAX_INSIGHT_SECTIONS {
                    let names = sections
                        .iter()
                        .filter_map(|section| section.get("title").and_then(serde_json::Value::as_str))
                        .map(str::trim)
                        .filter(|name| !name.is_empty())
                        .collect::<Vec<_>>()
                        .join("、");
                    bail!(
                        "insight_add 分组数量已达上限 {}（当前分组：{}），请继续写到已有分组或改用 insight_set 精简合并",
                        SIDEBAR_MAX_INSIGHT_SECTIONS,
                        names
                    );
                }
                sections.push(serde_json::json!({ "title": section_title, "items": [] }));
                sections.len() - 1
            };
            // Duplicate detection across every section; a repeated point is a
            // model loop smell and should be rejected instead of silently added.
            for section in sections.iter() {
                if let Some(items) = section.get("items").and_then(serde_json::Value::as_array) {
                    for item in items {
                        let existing_title = item.get("title").and_then(serde_json::Value::as_str).unwrap_or("").trim();
                        let existing_text = item.get("text").and_then(serde_json::Value::as_str).unwrap_or("").trim();
                        if existing_title == item_title && existing_text == item_text {
                            bail!("insight_add: 这条信息点已经存在，不要重复写入；请继续写入下一条或读取下一段材料");
                        }
                    }
                }
            }
            let before_items: usize = sections
                .iter()
                .map(|section| {
                    section
                        .get("items")
                        .and_then(serde_json::Value::as_array)
                        .map(Vec::len)
                        .unwrap_or(0)
                })
                .sum();
            if before_items >= SIDEBAR_MAX_INSIGHT_ITEMS {
                bail!("insight_add 信息点数量已达上限 {}", SIDEBAR_MAX_INSIGHT_ITEMS);
            }
            let target = &mut sections[target_index];
            if !target.get("items").map(serde_json::Value::is_array).unwrap_or(false) {
                target["items"] = serde_json::Value::Array(Vec::new());
            }
            target["items"]
                .as_array_mut()
                .expect("target items array")
                .push(serde_json::json!({ "title": item_title, "text": item_text }));
            let insights = sidebar_normalize_insights(&insights);
            let (section_count, item_count) = sidebar_insight_counts(&insights);
            let label = insights.get("label").and_then(serde_json::Value::as_str).unwrap_or("信息点").to_string();
            bundle["insights"] = insights;
            serde_json::json!({
                "action": "insight_add",
                "label": label,
                "title": item_title,
                "section": section_title,
                "sections": section_count,
                "items": item_count,
            })
        }
        "insight_update" => {
            let string_arg = |names: &[&str]| -> String {
                names
                    .iter()
                    .find_map(|name| args.get(*name).and_then(serde_json::Value::as_str))
                    .unwrap_or("")
                    .trim()
                    .to_string()
            };
            let id = string_arg(&["id", "key", "item_id"]);
            if id.is_empty() {
                bail!("insight_update 缺少 id");
            }
            let item_title = sidebar_clean_block(&string_arg(&["title", "name"]), 60);
            let item_text = sidebar_clean_block(&string_arg(&["text", "value", "content", "detail"]), 600);
            if item_title.is_empty() && item_text.is_empty() {
                bail!("insight_update 至少需要 title 或 text");
            }
            let mut insights = sidebar_normalize_insights(
                &bundle
                    .get("insights")
                    .filter(|value| !value.is_null())
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "label": "信息点", "title": "", "sections": [] })),
            );
            let available = sidebar_available_insight_ids(&insights);
            let mut found = false;
            if let Some(sections) = insights.get_mut("sections").and_then(serde_json::Value::as_array_mut) {
                for section in sections {
                    if let Some(items) = section.get_mut("items").and_then(serde_json::Value::as_array_mut) {
                        for item in items {
                            if item.get("id").and_then(serde_json::Value::as_str).map(str::trim) == Some(id.as_str()) {
                                if !item_title.is_empty() {
                                    item["title"] = serde_json::Value::String(item_title.clone());
                                }
                                if !item_text.is_empty() {
                                    item["text"] = serde_json::Value::String(item_text.clone());
                                }
                                found = true;
                            }
                        }
                    }
                }
            }
            if !found {
                bail!("insight_update: 信息点不存在：{id}；当前可用 id：{available}");
            }
            let insights = sidebar_normalize_insights(&insights);
            let label = insights.get("label").and_then(serde_json::Value::as_str).unwrap_or("信息点").to_string();
            let updated_title = insights
                .get("sections")
                .and_then(serde_json::Value::as_array)
                .and_then(|sections| {
                    sections.iter().find_map(|section| {
                        section
                            .get("items")
                            .and_then(serde_json::Value::as_array)
                            .and_then(|items| {
                                items.iter().find_map(|item| {
                                    if item.get("id").and_then(serde_json::Value::as_str) == Some(id.as_str()) {
                                        item.get("title").and_then(serde_json::Value::as_str).map(str::to_string)
                                    } else {
                                        None
                                    }
                                })
                            })
                    })
                })
                .unwrap_or_default();
            bundle["insights"] = insights;
            serde_json::json!({
                "action": "insight_update",
                "id": id,
                "title": updated_title,
                "label": label,
            })
        }
        "clips_set" => {
            let clips = sidebar_parse_chapter_clips_set(args, duration_s)?;
            let count = clips.len();
            let last_end = clips
                .last()
                .and_then(|item| item.get("end_s"))
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            bundle["clips"] = serde_json::Value::Array(clips);
            bundle["clips_mode"] = serde_json::Value::String(SIDEBAR_CLIPS_MODE_CHAPTERS.to_string());
            serde_json::json!({
                "action": "clips_set",
                "count": count,
                "last_end_s": last_end,
            })
        }
        "clip_add" => {
            let start_raw = sidebar_parse_time(args.get("start_s"))
                .ok_or_else(|| anyhow!("clip_add 的 start_s 无效（需要视频总秒数，例如 6:32 写 392）"))?;
            let end_raw = sidebar_parse_time(args.get("end_s"))
                .ok_or_else(|| anyhow!("clip_add 的 end_s 无效（需要视频总秒数）"))?;
            if !start_raw.is_finite() || start_raw < 0.0 {
                bail!("clip_add 的 start_s 无效");
            }
            if !end_raw.is_finite() {
                bail!("clip_add 的 end_s 无效");
            }
            if duration_s > 0.0 {
                if start_raw > duration_s + 1.0 {
                    bail!("clip_add 的 start_s 超出视频时长 {duration_s} 秒");
                }
                if end_raw > duration_s + 1.0 {
                    bail!("clip_add 的 end_s 超出视频时长 {duration_s} 秒");
                }
            }
            let start = if duration_s > 0.0 { start_raw.min(duration_s) } else { start_raw };
            let end = if duration_s > 0.0 { end_raw.min(duration_s) } else { end_raw };
            if end <= start + 0.25 {
                bail!("clip_add 的 end_s 必须大于 start_s，且每段都要有实际时长");
            }
            let title = sidebar_clean_block(
                args.get("title")
                    .or_else(|| args.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
                SIDEBAR_CLIP_TITLE_MAX,
            );
            if title.is_empty() {
                bail!("clip_add 的 title 不能为空");
            }
            let reason = sidebar_clean_block(
                args.get("reason")
                    .or_else(|| args.get("summary"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
                SIDEBAR_CLIP_REASON_MAX,
            );
            if reason.is_empty() {
                bail!("clip_add 的 reason 不能为空：用 1 句话总结这一段讲了什么");
            }
            let existing = bundle
                .get("clips")
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            if !sidebar_clips_cover_full(&existing, duration_s) {
                bail!(
                    "clip_add 需要已有完整分段作为基础：当前 clips 为空或未完整覆盖整期。请立即调用 clips_set 提交从 0 到 {} 秒覆盖整期的完整 clips 数组后再用 clip_add 细化，不要继续调用 clip_add / clip_update",
                    mmss(duration_s.max(0.0) as u64)
                );
            }
            let mut rows: Vec<serde_json::Value> = Vec::new();
            for item in existing {
                let old_start = item.get("start_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let old_end = item.get("end_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                if old_end <= start + 0.05 || old_start >= end - 0.05 {
                    rows.push(item);
                    continue;
                }
                if old_start < start - 0.25 {
                    let mut left = item.clone();
                    left["end_s"] = serde_json::Value::from(sidebar_round_seconds(start));
                    rows.push(left);
                }
                if old_end > end + 0.25 {
                    let mut right = item.clone();
                    right["start_s"] = serde_json::Value::from(sidebar_round_seconds(end));
                    right["id"] = serde_json::Value::String(String::new());
                    rows.push(right);
                }
            }
            let mut used: HashSet<String> = rows
                .iter()
                .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(str::to_string)
                .collect();
            let new_id = sidebar_choose_id(
                &format!("c{}", sidebar_round_ms(start)),
                &mut used,
            );
            rows.push(serde_json::json!({
                "id": new_id,
                "start_s": sidebar_round_seconds(start),
                "end_s": sidebar_round_seconds(end),
                "title": title,
                "reason": reason,
            }));
            sidebar_sort_clips(&mut rows);
            sidebar_assign_clip_ids(&mut rows);
            // Snap the split boundaries so the partition remains exact.
            if let Some(first) = rows.first_mut() {
                first["start_s"] = serde_json::Value::from(0.0);
            }
            if duration_s > 0.0 {
                if let Some(last) = rows.last_mut() {
                    last["end_s"] = serde_json::Value::from(sidebar_round_seconds(duration_s));
                }
            }
            for index in 0..rows.len().saturating_sub(1) {
                let boundary = sidebar_round_seconds(
                    rows[index]
                        .get("end_s")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                );
                rows[index]["end_s"] = serde_json::Value::from(boundary);
                rows[index + 1]["start_s"] = serde_json::Value::from(boundary);
            }
            let actual_id = rows
                .iter()
                .find(|item| {
                    item.get("start_s").and_then(serde_json::Value::as_f64).map(|v| (v - sidebar_round_seconds(start)).abs() < 0.02).unwrap_or(false)
                        && item.get("title").and_then(serde_json::Value::as_str) == Some(title.as_str())
                })
                .and_then(|item| item.get("id").and_then(serde_json::Value::as_str))
                .unwrap_or(&new_id)
                .to_string();
            let count = rows.len();
            bundle["clips"] = serde_json::Value::Array(rows);
            bundle["clips_mode"] = serde_json::Value::String(SIDEBAR_CLIPS_MODE_CHAPTERS.to_string());
            serde_json::json!({
                "action": "clip_add",
                "id": actual_id,
                "count": count,
                "start_s": sidebar_round_seconds(start),
                "end_s": sidebar_round_seconds(end),
            })
        }
        "clip_update" => {
            let id = args
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                bail!("clip_update 缺少 id");
            }
            let clips = bundle
                .get_mut("clips")
                .and_then(serde_json::Value::as_array_mut)
                .ok_or_else(|| anyhow!("clip_update: 当前没有分段"))?;
            if clips.is_empty() {
                bail!("clip_update: 当前没有分段");
            }
            let title = sidebar_clean_block(
                args.get("title")
                    .or_else(|| args.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
                SIDEBAR_CLIP_TITLE_MAX,
            );
            let reason = sidebar_clean_block(
                args.get("reason")
                    .or_else(|| args.get("summary"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
                SIDEBAR_CLIP_REASON_MAX,
            );
            if title.is_empty() && reason.is_empty() {
                bail!("clip_update 至少需要 title 或 reason");
            }
            let available = sidebar_available_ids(clips);
            let target = clips
                .iter_mut()
                .find(|item| item.get("id").and_then(serde_json::Value::as_str).map(str::trim) == Some(id.as_str()))
                .ok_or_else(|| {
                    anyhow!("clip_update: 分段不存在：{id}；当前可用 id：{available}。id 必须原样取自当前 state.clips[].id，不要按秒数猜")
                })?;
            if !title.is_empty() {
                target["title"] = serde_json::Value::String(title);
            }
            if !reason.is_empty() {
                target["reason"] = serde_json::Value::String(reason);
            }
            serde_json::json!({ "action": "clip_update", "id": id })
        }
        _ => bail!("未知的 sidebar 修改工具：{tool}"),
    };
    sidebar_sync_bundle_fields(bundle);
    let revision = bundle
        .get("revision")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1)
        .saturating_add(1);
    bundle["revision"] = serde_json::Value::from(revision);
    let state = serde_json::json!({
        "overview": bundle.get("overview").cloned().unwrap_or(serde_json::Value::Null),
        "clips": bundle.get("clips").cloned().unwrap_or(serde_json::Value::Null),
        "insights": bundle.get("insights").cloned().unwrap_or(serde_json::Value::Null),
    });
    Ok(serde_json::json!({
        "ok": true,
        "revision": revision,
        "result": result,
        "state": state,
    }))
}

fn decode_sidebar_image_data_url(raw: &str) -> Option<(Vec<u8>, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (mime, encoded) = if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',')?;
        (
            meta.split(';')
                .next()
                .unwrap_or("image/png")
                .to_ascii_lowercase(),
            payload,
        )
    } else {
        ("image/png".to_string(), trimmed)
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .ok()?;
    let ext = if mime.contains("jpeg") || mime.contains("jpg") {
        "jpg"
    } else if mime.contains("webp") {
        "webp"
    } else {
        "png"
    };
    Some((bytes, ext.to_string()))
}

fn sidebar_numeric_turn_id(id: &str, suffix: &str) -> bool {
    let Some(rest) = id.strip_prefix("side-") else {
        return false;
    };
    let Some(number) = rest.strip_suffix(suffix) else {
        return false;
    };
    !number.is_empty() && number.chars().all(|ch| ch.is_ascii_digit())
}

fn sidebar_is_qa_user_step(step: &AgentStepView) -> bool {
    step.kind == "user"
        && (step.id.starts_with("side-user-") || sidebar_numeric_turn_id(&step.id, "-user"))
}

fn sidebar_is_qa_reply_step(step: &AgentStepView) -> bool {
    step.kind == "assistant"
        && (step.id.starts_with("side-reply-") || sidebar_numeric_turn_id(&step.id, "-reply"))
}

fn sidebar_qa_process_item(step: &AgentStepView) -> serde_json::Value {
    serde_json::json!({
        "id": step.id,
        "kind": step.kind,
        "title": step.title,
        "meta": step.meta,
        "state": step.state,
        "detail": clip(&step.detail, 240),
        "thinking": clip(&step.thinking, 4000),
        "tool": step.tool,
    })
}

fn sidebar_qa_items_from_steps(steps: &[AgentStepView]) -> Vec<serde_json::Value> {
    let mut items: Vec<serde_json::Value> = Vec::new();
    let mut pending_process: Vec<serde_json::Value> = Vec::new();
    for step in steps {
        if sidebar_is_qa_user_step(step) {
            let text = if !step.thinking.trim().is_empty() {
                step.thinking.trim().to_string()
            } else {
                step.detail.trim().to_string()
            };
            let images: Vec<serde_json::Value> = step
                .images
                .iter()
                .map(|image| {
                    serde_json::json!({
                        "key": image.key,
                        "label": image.label,
                    })
                })
                .collect();
            items.push(serde_json::json!({
                "id": step.id,
                "role": "user",
                "text": clip(&text, 2000),
                "at": step.at,
                "images": images,
            }));
            pending_process.clear();
            continue;
        }
        if sidebar_is_qa_reply_step(step) {
            let mut text = if !step.thinking.trim().is_empty() {
                step.thinking.trim().to_string()
            } else {
                step.detail.trim().to_string()
            };
            let mut sources: Vec<String> = Vec::new();
            if let Some((answer, rest)) = text.rsplit_once("\n\n依据：") {
                sources = rest
                    .split('·')
                    .map(str::trim)
                    .filter(|source| !source.is_empty())
                    .map(str::to_string)
                    .collect();
                text = answer.trim().to_string();
            }
            let process = std::mem::take(&mut pending_process);
            items.push(serde_json::json!({
                "id": step.id,
                "role": "assistant",
                "text": clip(&text, 12_000),
                "sources": sources,
                "at": step.at,
                "process": process,
            }));
            continue;
        }
        let ask_think = step.kind == "thinking"
            && step.id.starts_with("side-")
            && step.id.ends_with("-think");
        let followup_process = step.id.starts_with("side-follow-")
            && matches!(
                step.kind.as_str(),
                "prompt" | "thinking" | "tool_call" | "tool_result" | "error"
            );
        if followup_process || (ask_think && !step.id.starts_with("side-draft-")) {
            pending_process.push(sidebar_qa_process_item(step));
        }
    }
    items
}

fn sidebar_ask_input(
    opened: &OpenedVideo,
    bundle: Option<&serde_json::Value>,
    taste: &serde_json::Value,
    scope: &str,
    position_s: f64,
    question: &str,
) -> String {
    let mut user = String::new();
    user.push_str("## 当前视频\n");
    user.push_str(&format!("标题：{}\n", opened.title));
    user.push_str(&format!("UP：{}\n", opened.up_name));
    user.push_str(&format!(
        "分区：{} · 时长：{}\n",
        opened.tname,
        mmss(opened.duration_s)
    ));
    user.push_str(&format!(
        "播放位置：{} / {}\n",
        mmss(position_s.max(0.0) as u64),
        mmss(opened.duration_s)
    ));
    if !opened.desc.trim().is_empty() {
        user.push_str(&format!("简介：{}\n", clip(&opened.desc, 900)));
    }
    if let Some(bundle) = bundle {
        let summary = bundle
            .get("summary")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if !summary.trim().is_empty() {
            user.push_str(&format!("\n## 已有速览\n{}\n", summary));
        }
        if let Some(insights) = bundle.get("insights") {
            let (sections, items) = sidebar_insight_counts(insights);
            if sections > 0 {
                let label = insights
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .unwrap_or("信息点");
                user.push_str(&format!(
                    "\n## 已提取的信息点（{label} · {sections} 组 · {items} 条）\n{}\n",
                    clip(&pretty_json(insights), 6_000)
                ));
            }
        }
    }
    match scope {
        "taste" => {
            user.push_str("\n## 口味记忆\n");
            user.push_str(&clip(
                &serde_json::to_string(taste).unwrap_or_default(),
                1_800,
            ));
            user.push_str("\n这是从少量行为归纳的暂定偏好，不是绝对结论；回答时保持不确定性和多样性。\n");
        }
        "video" => {
            if !opened.cues.is_empty() {
                user.push_str("\n## 官方字幕节选（整期，按时间顺序，可能已均匀抽样）\n");
                user.push_str(&sidebar_cue_lines(&opened.cues, 100, 7_500));
            } else {
                user.push_str("\n## 官方字幕\n无官方字幕；如果问题涉及口播内容，要说明只能依据简介/速览判断。\n");
            }
        }
        _ => {
            let from = (position_s - 20.0).max(0.0);
            let to = (position_s + 40.0).min(opened.duration_s.max(1) as f64);
            let local: Vec<crate::fishwatch::transcript::Segment> = opened
                .cues
                .iter()
                .filter(|cue| cue.end_s >= from && cue.start_s <= to)
                .cloned()
                .collect();
            if local.is_empty() {
                user.push_str("\n## 当前片段字幕\n当前片段附近没有字幕，只能结合视频信息、速览和播放位置回答；如果无法判断请直说。\n");
            } else {
                user.push_str(&format!(
                    "\n## 当前片段字幕（{}–{}）\n",
                    mmss(from as u64),
                    mmss(to as u64)
                ));
                user.push_str(&sidebar_cue_lines(&local, 40, 3_000));
            }
        }
    }
    user.push_str(&format!("\n## 用户问题\n{}\n", question.trim()));
    user.push_str("\n请输出回答 JSON。");
    user
}

fn sidebar_parse_answer(
    raw: &str,
    scope: &str,
    has_bundle: bool,
) -> (String, Vec<String>) {
    let parsed = extract_json_object(raw)
        .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok());
    let mut answer = parsed
        .as_ref()
        .and_then(|value| value.get("answer"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_string();
    if answer.is_empty() {
        answer = clip(raw.trim(), 1_200);
    }
    let mut sources = string_items(
        parsed.as_ref().and_then(|value| value.get("sources")),
        3,
        60,
    );
    if sources.is_empty() {
        sources.push(
            match scope {
                "taste" => "口味记忆",
                "video" => "整期字幕",
                _ => "当前片段",
            }
            .to_string(),
        );
    }
    if !has_bundle && scope == "segment" {
        // No extra mutation: a source label is still honest about what the
        // answer could rely on.
        sources.retain(|source| source != "视频速览");
    }
    (answer, sources)
}

/// History title for a video's AI-sidebar conversation: `生成-<视频名>`.
fn sidebar_chat_title(title: &str) -> String {
    let clean = collapse_ws(title);
    let clean = clean.trim();
    if clean.is_empty() {
        "生成-视频".to_string()
    } else {
        format!("生成-{}", clip(clean, 80))
    }
}

/// Append one AI-sidebar Q&A turn to the per-video history conversation.
/// The caller passes the previously saved entry (if any) so every question
/// asked for a video grows the same transcript. Visible steps mirror main
/// chat rows (`user` / `assistant`) so selecting it in 历史记录 paints the
/// conversation with the existing Agent transcript.
#[allow(clippy::too_many_arguments)]
fn append_sidebar_turn(
    previous: Option<SavedChat>,
    opened: &OpenedVideo,
    model: &str,
    question: &str,
    answer: &str,
    sources: &[String],
    asked: &Asked,
    elapsed_ms: u64,
    at_ms: i64,
) -> SavedChat {
    let entry_id = format!("sidebar-{}", sidebar_safe_id(&opened.bvid));
    let mut saved = previous.unwrap_or_else(|| {
        let work_dir = std::env::temp_dir()
            .join("biibiagent-fish-chat")
            .join(format!("chat-{entry_id}"));
        let _ = std::fs::create_dir_all(&work_dir);
        SavedChat {
            id: entry_id.clone(),
            title: sidebar_chat_title(&opened.title),
            agent: AgentView::begin_chat(model),
            work_dir: work_dir.to_string_lossy().to_string(),
            session: opencode_session("sidebar"),
            ..SavedChat::default()
        }
    });
    saved.id = entry_id;
    saved.title = sidebar_chat_title(&opened.title);
    if saved.work_dir.trim().is_empty() {
        let work_dir = std::env::temp_dir()
            .join("biibiagent-fish-chat")
            .join(format!("chat-{}", saved.id));
        let _ = std::fs::create_dir_all(&work_dir);
        saved.work_dir = work_dir.to_string_lossy().to_string();
    }
    if saved.session.trim().is_empty() {
        saved.session = opencode_session("sidebar");
    }
    let has_system = saved
        .messages
        .first()
        .and_then(|message| message.get("role"))
        .and_then(serde_json::Value::as_str)
        == Some("system");
    if !has_system {
        saved.messages.insert(
            0,
            serde_json::json!({ "role": "system", "content": SIDEBAR_ASK_SYSTEM }),
        );
    }
    saved
        .messages
        .push(serde_json::json!({ "role": "user", "content": question.trim() }));
    let mut assistant = serde_json::json!({ "role": "assistant", "content": answer.trim() });
    if !asked.reasoning.trim().is_empty() {
        assistant["reasoning_content"] = serde_json::json!(asked.reasoning);
    }
    saved.messages.push(assistant);
    saved.opened = Some(opened.clone());

    {
        let agent = &mut saved.agent;
        agent.model = model.to_string();
        agent.set_video(
            &opened.bvid,
            &opened.title,
            &opened.up_name,
            &opened.cover,
            opened.duration_s,
        );
        if agent.system_prompt.trim().is_empty() {
            agent.system_prompt = SIDEBAR_ASK_SYSTEM.to_string();
        }
        let turn = agent
            .steps
            .iter()
            .filter(|step| step.kind == "user")
            .count()
            + 1;
        let mut transcript = answer.trim().to_string();
        if !sources.is_empty() {
            transcript.push_str("\n\n依据：");
            transcript.push_str(&sources.join(" · "));
        }
        agent.steps.push(AgentStepView {
            id: format!("side-{turn}-user"),
            at: at_ms,
            kind: "user".to_string(),
            title: String::new(),
            state: "ok".to_string(),
            detail: clip(&collapse_ws(question.trim()), 180),
            thinking: question.trim().to_string(),
            tool: "user".to_string(),
            ..AgentStepView::default()
        });
        let reasoning = asked.reasoning.trim();
        let qa_thought = if !reasoning.is_empty() {
            clip(reasoning, 12_000)
        } else {
            format!(
                "模型结合视频速览、{} 和提问生成了回答。\n耗时：{} ms · 输入 {} tok（缓存命中 {}）· 输出 {} tok\n输出：{} 字符",
                if sources.is_empty() {
                    "视频信息".to_string()
                } else {
                    sources.join("、")
                },
                elapsed_ms,
                asked.tokens_in,
                asked.tokens_cached,
                asked.tokens_out,
                answer.trim().chars().count()
            )
        };
        agent.steps.push(AgentStepView {
            id: format!("side-{turn}-think"),
            at: at_ms.saturating_add(1),
            kind: "thinking".to_string(),
            title: "思考".to_string(),
            meta: model.to_string(),
            state: "ok".to_string(),
            detail: format!(
                "问答模型调用 · 输入 {} tok · 输出 {} tok · {} 条依据",
                asked.tokens_in,
                asked.tokens_out,
                sources.len()
            ),
            thinking: qa_thought,
            output: clip(&asked.response, 12_000),
            tool: "deepseek".to_string(),
            ms: elapsed_ms,
            tokens: asked.tokens_in.saturating_add(asked.tokens_out),
            ..AgentStepView::default()
        });
        agent.steps.push(AgentStepView {
            id: format!("side-{turn}-reply"),
            at: at_ms.saturating_add(2),
            kind: "assistant".to_string(),
            title: "Agent".to_string(),
            state: "ok".to_string(),
            detail: clip(&collapse_ws(answer.trim()), 180),
            thinking: clip(&transcript, 12_000),
            tool: "assistant".to_string(),
            ms: elapsed_ms,
            tokens: asked.tokens_in.saturating_add(asked.tokens_out),
            ..AgentStepView::default()
        });
        agent.state = "idle".to_string();
        agent.note = format!("AI 陪看问答 · 共 {turn} 轮");
        agent.tokens_in = agent.tokens_in.saturating_add(asked.tokens_in);
        agent.tokens_out = agent.tokens_out.saturating_add(asked.tokens_out);
        agent.tokens_cached = agent
            .tokens_cached
            .saturating_add(asked.tokens_cached.min(asked.tokens_in));
        agent.cost_tokens = agent
            .cost_tokens
            .saturating_add(asked.tokens_in)
            .saturating_add(asked.tokens_out);
        agent.cost_cny += asked.cost_cny;
        agent.model_ms = agent.model_ms.saturating_add(elapsed_ms);
        agent.updated_at = now();
    }
    saved.tokens_in = saved.agent.tokens_in;
    saved.tokens_out = saved.agent.tokens_out;
    saved.tokens_cached = saved.agent.tokens_cached;
    saved.cost_cny = saved.agent.cost_cny;
    saved.model_ms = saved.agent.model_ms;
    saved
}

/// Render the auto-generated sidebar overview (summary and clip guide) as the
/// opening assistant message of the video's history conversation.
fn sidebar_overview_text(bundle: &serde_json::Value) -> String {
    let direct = bundle
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let derived = if direct.is_empty() {
        bundle
            .get("overview")
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("text").and_then(serde_json::Value::as_str))
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n\n")
            })
            .unwrap_or_default()
    } else {
        direct.to_string()
    };
    let summary = derived.trim();
    let mut out = String::new();
    if !summary.is_empty() {
        out.push_str(summary);
        out.push_str("\n\n");
    }
    if let Some(highlights) = bundle
        .get("highlights")
        .and_then(serde_json::Value::as_array)
    {
        let mut rows = Vec::new();
        for item in highlights.iter() {
            let start = sidebar_parse_time(item.get("start_s"))
                .unwrap_or(0.0)
                .max(0.0);
            let end = sidebar_parse_time(item.get("end_s"))
                .filter(|end| end.is_finite() && *end > start + 0.25);
            let time_text = match end {
                Some(end) => format!("{}–{}", mmss(start as u64), mmss(end as u64)),
                None => mmss(start as u64),
            };
            let title = item
                .get("title")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .unwrap_or("重点片段");
            let reason = item
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let mut row = format!("· {time_text} {title}");
            if !reason.is_empty() {
                row.push_str(&format!("：{reason}"));
            }
            rows.push(row);
        }
        if !rows.is_empty() {
            out.push_str("片段导引：\n");
            for row in rows {
                out.push_str(&row);
                out.push('\n');
            }
        }
    }
    out.trim().to_string()
}

fn sidebar_clock_seconds(token: &str) -> Option<f64> {
    let parts: Vec<&str> = token.trim().split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    let mut total = 0.0f64;
    for part in parts {
        let value: f64 = part.trim().parse().ok()?;
        if !value.is_finite() || value < 0.0 {
            return None;
        }
        total = total * 60.0 + value;
    }
    Some(total)
}

/// Parse the rendered `速览段落 + 片段导引：· mm:ss 标题：理由` text saved by
/// older sidebar history entries back into structured overview and clips.
fn sidebar_parse_rendered_overview(rendered: &str) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    let marker = "片段导引：";
    let mut split_at = None;
    let mut search = 0usize;
    while let Some(offset) = rendered[search..].find(marker) {
        let absolute = search + offset;
        if absolute == 0 || rendered.as_bytes().get(absolute - 1) == Some(&b'\n') {
            split_at = Some(absolute);
            break;
        }
        search = absolute + marker.len();
    }
    let (prose, bullets) = match split_at {
        Some(position) => (
            rendered[..position].trim(),
            Some(&rendered[position + marker.len()..]),
        ),
        None => (rendered.trim(), None),
    };
    let overview = sidebar_overview_blocks_from_summary(prose);
    let mut clips = Vec::new();
    if let Some(bullets) = bullets {
        let mut used = HashSet::new();
        for raw in bullets.lines() {
            let line = raw
                .trim()
                .trim_start_matches(|ch: char| matches!(ch, '·' | '•' | '-' | '*'))
                .trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(2, char::is_whitespace);
            let Some(time_token) = parts.next() else {
                continue;
            };
            let rest = parts.next().unwrap_or("").trim();
            let Some((start_s, end_s)) = sidebar_parse_rendered_time_range(time_token) else {
                continue;
            };
            let (title, reason) = rest.split_once('：').unwrap_or((rest, ""));
            let title = title.trim();
            if title.is_empty() {
                continue;
            }
            let reason = reason.trim();
            let id = sidebar_choose_id(&format!("c{}", sidebar_round_ms(start_s)), &mut used);
            let mut clip_item = serde_json::json!({
                "id": id,
                "start_s": start_s,
                "title": clip(title, 40),
                "reason": clip(reason, 80),
            });
            if let Some(end_s) = end_s {
                clip_item["end_s"] = serde_json::Value::from(end_s);
            }
            clips.push(clip_item);
        }
    }
    (overview, clips)
}

fn sidebar_legacy_bundle(
    bvid: &str,
    title: &str,
    up_name: &str,
    cover: &str,
    duration_s: u64,
    model: &str,
    rendered: &str,
) -> Option<serde_json::Value> {
    let (overview, mut clips) = sidebar_parse_rendered_overview(rendered);
    if overview.is_empty() {
        return None;
    }
    sidebar_fill_clip_ends(&mut clips, duration_s as f64);
    let mut bundle = serde_json::json!({
        "bvid": bvid,
        "title": title,
        "up_name": up_name,
        "cover": cover,
        "duration_s": duration_s,
        "tname": "",
        "generated_at": now(),
        "model": model,
        "revision": 1,
        "phase": "ready",
        "overview": overview,
        "clips": clips,
        "summary": "",
        "highlights": [],
        "tags": [],
        "recommendations": [],
        "evidence": { "subtitle_cues": 0, "danmaku_peaks": 0 },
        "from_history": true,
    });
    sidebar_ensure_structured(&mut bundle);
    Some(bundle)
}

/// Rebuild the live sidebar bundle from a saved `生成-<视频名>` history entry.
/// Newer entries carry the exact structured `sidebar_bundle`; legacy entries
/// are reconstructed from the rendered overview plus clip bullets.
fn sidebar_bundle_from_saved(saved: &SavedChat, bvid: &str) -> Option<serde_json::Value> {
    let agent = &saved.agent;
    let title = if agent.title.trim().is_empty() {
        saved.title.trim_start_matches("生成-").trim().to_string()
    } else {
        agent.title.clone()
    };
    if let Some(mut bundle) = saved.sidebar_bundle.clone() {
        if bundle.is_object() {
            sidebar_ensure_structured(&mut bundle);
            let has_overview = bundle
                .get("overview")
                .and_then(serde_json::Value::as_array)
                .map(|items| !items.is_empty())
                .unwrap_or(false);
            if has_overview {
                bundle["bvid"] = serde_json::Value::String(bvid.to_string());
                if bundle
                    .get("title")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    bundle["title"] = serde_json::Value::String(title);
                }
                if bundle
                    .get("up_name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    bundle["up_name"] = serde_json::Value::String(agent.up_name.clone());
                }
                if bundle
                    .get("cover")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    bundle["cover"] = serde_json::Value::String(agent.cover.clone());
                }
                if bundle.get("duration_s").and_then(serde_json::Value::as_u64).unwrap_or(0) == 0 {
                    bundle["duration_s"] = serde_json::Value::from(agent.duration_s);
                }
                if bundle
                    .get("model")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    bundle["model"] = serde_json::Value::String(agent.model.clone());
                }
                if bundle
                    .get("phase")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    bundle["phase"] = serde_json::Value::String("ready".to_string());
                }
                if bundle.get("revision").and_then(serde_json::Value::as_u64).is_none() {
                    bundle["revision"] = serde_json::Value::from(1);
                }
                return Some(bundle);
            }
        }
    }
    let rendered = saved
        .agent
        .steps
        .iter()
        .find(|step| step.id == "side-overview")
        .map(|step| step.thinking.as_str())
        .filter(|text| !text.trim().is_empty())
        .or_else(|| {
            saved
                .messages
                .get(1)
                .filter(|message| {
                    message.get("role").and_then(serde_json::Value::as_str) == Some("assistant")
                })
                .and_then(|message| message.get("content"))
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or("");
    sidebar_legacy_bundle(
        bvid,
        &title,
        &agent.up_name,
        &agent.cover,
        agent.duration_s,
        &agent.model,
        rendered,
    )
}

fn sidebar_bvid_valid(value: &str) -> bool {
    let value = value.trim();
    value.len() == 12
        && value.starts_with("BV")
        && value[2..].chars().all(|ch| ch.is_ascii_alphanumeric())
}

fn sidebar_user_messages_mention_bvid(messages: &[serde_json::Value], bvid: &str) -> bool {
    if bvid.trim().is_empty() {
        return false;
    }
    messages.iter().any(|message| {
        if message.get("role").and_then(serde_json::Value::as_str) != Some("user") {
            return false;
        }
        let text = match message.get("content") {
            Some(serde_json::Value::String(text)) => text.clone(),
            Some(serde_json::Value::Array(parts)) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(serde_json::Value::as_str))
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        };
        text.contains(bvid.trim())
    })
}

/// Tools whose schema accepts a video `bvid` and may default to the current video.
fn sidebar_tool_accepts_bvid(name: &str) -> bool {
    matches!(
        name.trim(),
        "open_video"
            | "watch_clip"
            | "video_keywords"
            | "make_poster"
            | "video_peaks"
            | "related_videos"
            | "search_in_video"
            | "up_info"
            | "up_videos"
            | "subtitles"
            | "danmaku"
            | "comments"
            | "favorite"
            | "collect"
            | "follow"
    )
}

/// Sidebar tools run against the current video. Models sometimes leave `bvid`
/// empty, fill a placeholder like `BV1`, or carry over an unrelated id; bind
/// those calls to the current video unless the user explicitly named another
/// valid BV in the conversation. `watch_clip` is an independent-capable tool:
/// an explicit valid other BV is preserved because it can inspect any video.
fn sidebar_bind_tool_call_bvid(
    call: &mut AgentToolCall,
    current_bvid: &str,
    messages: &[serde_json::Value],
) {
    let current = current_bvid.trim();
    if current.is_empty() {
        return;
    }
    let call_name = call.name.trim().to_string();
    let mut args: serde_json::Value = if call.arguments.trim().is_empty() {
        serde_json::json!({})
    } else {
        match parse_tool_arguments_lenient(&call.arguments) {
            Ok(value @ serde_json::Value::Object(_)) => value,
            _ => return,
        }
    };
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    if !sidebar_tool_accepts_bvid(&call_name) && !obj.contains_key("bvid") {
        return;
    }
    let raw = obj
        .get("bvid")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let explicit_other =
        raw != current && sidebar_bvid_valid(&raw) && sidebar_user_messages_mention_bvid(messages, &raw);
    let independent_other =
        call_name == "watch_clip" && raw != current && sidebar_bvid_valid(&raw);
    if raw != current && !explicit_other && !independent_other {
        obj.insert(
            "bvid".to_string(),
            serde_json::Value::String(current.to_string()),
        );
        if let Ok(serialized) = serde_json::to_string(&args) {
            call.arguments = serialized;
        }
    }
}

const SIDEBAR_WATCH_CLIP_MAX_SEGMENTS: usize = 4;

enum SidebarWatchClipGuard {
    Allow,
    Duplicate(u64),
    Limit,
}

fn sidebar_watch_clip_key(call: &AgentToolCall, current_bvid: &str) -> (String, u64) {
    let args: serde_json::Value =
        parse_tool_arguments_lenient(&call.arguments).unwrap_or(serde_json::Value::Null);
    let bvid = args
        .get("bvid")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or(current_bvid.trim())
        .to_string();
    let start_s = args
        .get("start_s")
        .and_then(|value| {
            value
                .as_u64()
                .or_else(|| value.as_f64().map(|number| number.max(0.0) as u64))
        })
        .unwrap_or(0);
    (bvid, start_s)
}

/// Sidebar prewarm keeps the desktop 1-sheet-per-call picture budget: even if
/// the model asks for `window_s` / `max_sheets`, a sidebar `watch_clip` call
/// executes with `max_sheets = 1` (30 frames), matching the mobile sidebar.
fn sidebar_bounded_watch_clip_call(call: &AgentToolCall) -> AgentToolCall {
    if call.name != "watch_clip" {
        return call.clone();
    }
    let mut args = parse_tool_arguments_lenient(&call.arguments)
        .unwrap_or_else(|_| serde_json::json!({}));
    let Some(object) = args.as_object_mut() else {
        return call.clone();
    };
    object.insert("max_sheets".to_string(), serde_json::Value::from(1));
    let arguments = serde_json::to_string(&args).unwrap_or_else(|_| call.arguments.clone());
    AgentToolCall {
        id: call.id.clone(),
        name: call.name.clone(),
        arguments,
    }
}

fn sidebar_check_watch_clip(
    seen: &mut Vec<(String, u64)>,
    call: &AgentToolCall,
    current_bvid: &str,
) -> SidebarWatchClipGuard {
    let key = sidebar_watch_clip_key(call, current_bvid);
    if seen.contains(&key) {
        return SidebarWatchClipGuard::Duplicate(key.1);
    }
    if seen.len() >= SIDEBAR_WATCH_CLIP_MAX_SEGMENTS {
        return SidebarWatchClipGuard::Limit;
    }
    seen.push(key);
    SidebarWatchClipGuard::Allow
}

fn sidebar_skipped_tool_outcome(
    summary: impl Into<String>,
    payload: serde_json::Value,
) -> AgentToolOutcome {
    let text = pretty_json(&payload);
    AgentToolOutcome {
        content: text.clone(),
        output: text,
        summary: summary.into(),
        images: Vec::new(),
        bytes: 0,
        rate: None,
    }
}

fn sidebar_compact_mutation_payload(
    payload: &serde_json::Value,
    keep_state: bool,
) -> serde_json::Value {
    if keep_state {
        return payload.clone();
    }
    let mut compact = payload.clone();
    if let Some(obj) = compact.as_object_mut() {
        if obj.remove("state").is_some() {
            obj.insert(
                "state_omitted".to_string(),
                serde_json::Value::String(
                    "本轮还有后续修改工具调用；最新完整 state 会在本轮最后一个修改工具结果中返回。"
                        .to_string(),
                ),
            );
        }
    }
    compact
}

fn sidebar_content_marks_done(content: &str) -> bool {
    let cleaned = content
        .trim()
        .trim_end_matches(|ch: char| {
            ch.is_whitespace() || matches!(ch, '。' | '！' | '!' | '.' | '～' | '~')
        })
        .trim();
    matches!(cleaned, "完成" | "已完成")
}

fn sidebar_tool_title(tool: &str) -> &'static str {
    match tool {
        "overview_add" => "写入速览段落",
        "overview_update" => "细化速览段落",
        "overview_remove" => "删除速览段落",
        "insight_set" => "写入信息点",
        "insight_add" => "插入信息点",
        "insight_update" => "细化信息点",
        "clips_set" => "写入完整分段",
        "clip_add" => "新增片段导引",
        "clip_update" => "细化片段导引",
        "clip_remove" => "删除片段导引",
        "subtitles" => "读取字幕",
        "danmaku" => "读取弹幕",
        "comments" => "读取评论",
        "video_peaks" => "统计弹幕高能段",
        _ => "侧栏工具",
    }
}

fn sidebar_tool_result_detail(tool: &str, args: &serde_json::Value, payload: &serde_json::Value) -> String {
    let ok = payload.get("ok").and_then(serde_json::Value::as_bool).unwrap_or(false);
    if !ok {
        return clip(
            payload
                .get("error")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("工具执行失败"),
            180,
        );
    }
    let string_arg = |name: &str| {
        args.get(name)
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
    };
    match tool {
        "overview_add" | "overview_update" => {
            let id = payload
                .get("result")
                .and_then(|value| value.get("id"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let text = sidebar_clean_block(string_arg("text"), 500);
            let chars = text.chars().count();
            format!(
                "{} · {chars} 字 · {}",
                if id.is_empty() { "速览已更新" } else { id },
                clip(&text, 60)
            )
        }
        "overview_remove" => format!("已删除段落 {}", string_arg("id")),
        "insight_add" => {
            let result = payload.get("result").cloned().unwrap_or(serde_json::Value::Null);
            let section = result.get("section").and_then(serde_json::Value::as_str).unwrap_or("");
            let title = result.get("title").and_then(serde_json::Value::as_str).unwrap_or("");
            let items = result.get("items").and_then(serde_json::Value::as_u64).unwrap_or(0);
            format!("插入信息点 · {} / {} · 共 {items} 条", clip(section, 18), clip(title, 24))
        }
        "insight_update" => {
            let result = payload.get("result").cloned().unwrap_or(serde_json::Value::Null);
            let id = result.get("id").and_then(serde_json::Value::as_str).unwrap_or("");
            let title = result.get("title").and_then(serde_json::Value::as_str).unwrap_or("");
            format!("修改信息点 · {id} · {}", clip(title, 60))
        }
        "insight_set" => {
            let result = payload.get("result").cloned().unwrap_or(serde_json::Value::Null);
            let label = result
                .get("label")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .unwrap_or("信息点");
            let title = result
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            let sections = result
                .get("sections")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let items = result
                .get("items")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            if title.is_empty() {
                format!("{label} · {sections} 个分组 · {items} 条信息点")
            } else {
                format!(
                    "{label} · {} · {sections} 个分组 · {items} 条信息点",
                    clip(title, 24)
                )
            }
        }
        "clips_set" => {
            let result = payload.get("result").cloned().unwrap_or(serde_json::Value::Null);
            let count = result
                .get("count")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let last_end = result
                .get("last_end_s")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            format!(
                "完整分段 · {count} 段 · 0:00–{}",
                mmss(last_end.max(0.0) as u64)
            )
        }
        "clip_add" => {
            let start = sidebar_parse_time(args.get("start_s")).unwrap_or(0.0).max(0.0);
            let end = sidebar_parse_time(args.get("end_s"))
                .filter(|end| end.is_finite() && *end > start + 0.25);
            let range = match end {
                Some(end) => format!("{}–{}", mmss(start as u64), mmss(end as u64)),
                None => mmss(start as u64),
            };
            let id = payload
                .get("result")
                .and_then(|value| value.get("id"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            format!("{id} · {range} · {}", clip(string_arg("title"), 40))
        }
        "clip_update" => format!(
            "{} · {}",
            string_arg("id"),
            clip(
                if string_arg("title").is_empty() {
                    if string_arg("reason").is_empty() {
                        "已更新时间点"
                    } else {
                        string_arg("reason")
                    }
                } else {
                    string_arg("title")
                },
                60
            )
        ),
        "clip_remove" => format!("已删除片段 {}", string_arg("id")),
        "subtitles" => {
            let start = payload.get("start_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let end = payload.get("end_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let total = payload.get("total").and_then(serde_json::Value::as_u64).unwrap_or(0);
            format!("{}–{} · {total} 条字幕", mmss(start as u64), mmss(end as u64))
        }
        "danmaku" => {
            let start = payload.get("start_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let end = payload.get("end_s").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let total = payload.get("total").and_then(serde_json::Value::as_u64).unwrap_or(0);
            let sample = payload
                .get("items")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            format!("{}–{} · {total} 条弹幕（样本 {sample}）", mmss(start as u64), mmss(end as u64))
        }
        "comments" => {
            let total = payload.get("total").and_then(serde_json::Value::as_u64).unwrap_or(0);
            let sample = payload
                .get("items")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            format!("{total} 条评论（样本 {sample}）")
        }
        "video_peaks" => {
            let count = payload
                .get("peaks")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            format!("{count} 个弹幕高能段")
        }
        _ => "完成".to_string(),
    }
}

fn is_sidebar_quick_process_step(id: &str) -> bool {
    id.starts_with("side-tool-")
        || id.starts_with("side-draft-")
        || id == "side-prompt-quick"
        || id == "side-think-analyze"
}

fn is_sidebar_enrich_process_step(id: &str) -> bool {
    id.starts_with("side-enrich-") || id == "side-prompt-enrich"
}

fn is_sidebar_process_step(id: &str) -> bool {
    is_sidebar_quick_process_step(id) || is_sidebar_enrich_process_step(id)
}

/// Every row owned by the initial two-stage generation. Follow-up rows
/// (`side-user-*`, `side-follow-*`, `side-reply-*`) stay outside this set and
/// are kept after a fresh regeneration.
fn is_sidebar_generated_step(id: &str) -> bool {
    is_sidebar_process_step(id) || id == "side-draft" || id == "side-overview"
}

fn sidebar_entry_id(bvid: &str) -> String {
    format!("sidebar-{}", sidebar_safe_id(bvid))
}

/// Build the prompt row for one user interjection handled by a follow-up
/// Agent Loop round. It carries the exact message the model receives (video
/// context, current JSON state, the user's words and the tool instructions).
fn sidebar_prompt_step_followup(id: &str, user_prompt: &str, at_ms: i64) -> AgentStepView {
    AgentStepView {
        id: id.to_string(),
        at: at_ms,
        kind: "prompt".to_string(),
        title: "追加提示词".to_string(),
        meta: "当前内容 + 用户补充".to_string(),
        state: "ok".to_string(),
        detail: clip(&collapse_ws(user_prompt), 180),
        thinking: clip(user_prompt, 24_000),
        tool: "prompt".to_string(),
        ..AgentStepView::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn sidebar_tool_steps(
    prefix: &str,
    title: &str,
    tool: &str,
    arguments: &serde_json::Value,
    output: &serde_json::Value,
    detail: &str,
    ms: u64,
    at_ms: i64,
) -> [AgentStepView; 2] {
    let args_pretty = clip(&pretty_json(arguments), 12_000);
    let args_preview = clip(&collapse_ws(&args_pretty), 180);
    let output_pretty = clip(&pretty_json(output), 12_000);
    [
        AgentStepView {
            id: format!("{prefix}-call"),
            at: at_ms,
            kind: "tool_call".to_string(),
            title: title.to_string(),
            meta: tool.to_string(),
            state: "ok".to_string(),
            detail: args_preview,
            arguments: args_pretty,
            tool: tool.to_string(),
            ..AgentStepView::default()
        },
        AgentStepView {
            id: format!("{prefix}-result"),
            at: at_ms.saturating_add(1),
            kind: "tool_result".to_string(),
            title: title.to_string(),
            meta: tool.to_string(),
            state: "ok".to_string(),
            detail: detail.to_string(),
            output: output_pretty,
            tool: tool.to_string(),
            ms,
            ..AgentStepView::default()
        },
    ]
}

/// Build the process transcript for a fresh sidebar draft: the standalone
/// 初稿提示词 first, then one tool call/result pair per prefetched evidence
/// channel (video + subtitles, danmaku peaks, related videos), then the model
/// thinking row. The `Agent 初稿` assistant row is appended by
/// `apply_sidebar_overview`.
fn sidebar_prompt_step_quick_preparing(at_ms: i64) -> AgentStepView {
    AgentStepView {
        id: "side-prompt-quick".to_string(),
        at: at_ms,
        kind: "prompt".to_string(),
        title: "初稿提示词".to_string(),
        meta: "初稿生成".to_string(),
        state: "ok".to_string(),
        detail: "正在读取当前视频信息与字幕…".to_string(),
        thinking: "正在读取当前视频信息与字幕…".to_string(),
        tool: "prompt".to_string(),
        ..AgentStepView::default()
    }
}

fn sidebar_prompt_step_quick(prompt: &str, at_ms: i64) -> AgentStepView {
    AgentStepView {
        id: "side-prompt-quick".to_string(),
        at: at_ms,
        kind: "prompt".to_string(),
        title: "初稿提示词".to_string(),
        meta: "初稿生成".to_string(),
        state: "ok".to_string(),
        detail: clip(&collapse_ws(prompt), 180),
        thinking: clip(prompt, 24_000),
        tool: "prompt".to_string(),
        ..AgentStepView::default()
    }
}

fn sidebar_prompt_step_enrich(prompt: &str, at_ms: i64) -> AgentStepView {
    AgentStepView {
        id: "side-prompt-enrich".to_string(),
        at: at_ms,
        kind: "prompt".to_string(),
        title: "定稿提示词".to_string(),
        meta: "定稿生成".to_string(),
        state: "ok".to_string(),
        detail: clip(&collapse_ws(prompt), 180),
        thinking: clip(prompt, 32_000),
        tool: "prompt".to_string(),
        ..AgentStepView::default()
    }
}

fn sidebar_enrich_fallback_prompt(bundle: &serde_json::Value) -> String {
    let title = bundle
        .get("title")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let up_name = bundle
        .get("up_name")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let duration_s = bundle
        .get("duration_s")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let bvid = bundle
        .get("bvid")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let state = serde_json::json!({
        "overview": bundle.get("overview").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "clips": bundle.get("clips").cloned().unwrap_or(serde_json::Value::Array(Vec::new())),
        "insights": bundle.get("insights").cloned().unwrap_or(serde_json::Value::Null),
    });
    format!(
        "{guide}\n\n## 当前视频\n视频 BV：{bvid}\n标题：{title}\nUP：{up_name}\n时长：{duration_s} 秒\n\n## 当前 JSON\n{state}\n\n## 本次任务\n基于以上材料渐进完成定稿：需要补读时同轮并行发出读取调用（规则见上；每个字幕窗口/每段画面只读一次）；边读边写，每确认一部分立即用 overview_add / overview_update、insight_add 写入；clips 为空或未完整覆盖时先用 clips_set 提交 0–{duration_s} 秒完整 clips 数组，已有完整分段后再用 clip_add / clip_update 细化；全部完成后本轮 assistant content 写“完成”。最终 overview 2–3 段约 220–380 字，clips 覆盖 0–{duration_s} 秒，insights 覆盖整期、不重复不凑数。",
        state = pretty_json(&state),
        guide = SIDEBAR_FINAL_GUIDE
    )
}

#[allow(clippy::too_many_arguments)]
fn sidebar_fresh_process_steps(
    opened: &OpenedVideo,
    peak_items: &[serde_json::Value],
    recommendations: &[serde_json::Value],
    asked: &Asked,
    bundle: &serde_json::Value,
    model: &str,
    opened_ms: u64,
    gather_ms: u64,
    elapsed_ms: u64,
    prompt: &str,
    at_ms: i64,
) -> Vec<AgentStepView> {
    let mut steps = vec![sidebar_prompt_step_quick(prompt, at_ms)];
    let cue_count = opened.cues.len();
    let info_args = serde_json::json!({ "bvid": opened.bvid, "cid": opened.cid });
    let info_out = serde_json::json!({
        "bvid": opened.bvid,
        "cid": opened.cid,
        "title": opened.title,
        "up_name": opened.up_name,
        "tname": opened.tname,
        "duration_s": opened.duration_s,
        "views": opened.view,
        "subtitle_cues": cue_count,
        "comments": opened.comments.len(),
        "desc": clip(opened.desc.trim(), 300),
    });
    let info_detail = format!(
        "{} · {} · {} 条字幕",
        clip(opened.title.trim(), 60),
        mmss(opened.duration_s),
        cue_count
    );
    steps.extend(sidebar_tool_steps(
        "side-tool-info",
        "读取视频信息与字幕",
        "open_video",
        &info_args,
        &info_out,
        &info_detail,
        opened_ms,
        at_ms,
    ));
    let peaks_args = serde_json::json!({
        "bvid": opened.bvid,
        "cid": opened.cid,
        "duration_s": opened.duration_s,
    });
    let peaks_out = serde_json::json!({
        "count": peak_items.len(),
        "peaks": peak_items,
    });
    let peaks_detail = if peak_items.is_empty() {
        "无弹幕高能片段".to_string()
    } else {
        format!("{} 个弹幕高能片段", peak_items.len())
    };
    steps.extend(sidebar_tool_steps(
        "side-tool-peaks",
        "弹幕高能片段",
        "danmaku_peaks",
        &peaks_args,
        &peaks_out,
        &peaks_detail,
        gather_ms,
        at_ms.saturating_add(2),
    ));
    if !recommendations.is_empty() {
        let related_args = serde_json::json!({ "bvid": opened.bvid });
        let related_out = serde_json::json!({
            "count": recommendations.len(),
            "items": recommendations,
        });
        let related_detail = format!("{} 条相关推荐", recommendations.len());
        steps.extend(sidebar_tool_steps(
            "side-tool-related",
            "相关推荐",
            "related_videos",
            &related_args,
            &related_out,
            &related_detail,
            gather_ms,
            at_ms.saturating_add(4),
        ));
    }

    let summary_chars = bundle
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .map(|text| text.trim().chars().count())
        .unwrap_or(0);
    let highlight_count = bundle
        .get("highlights")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let think_detail = format!(
        "快速初稿模型调用 · 输入 {} tok · 输出 {} tok · {} 字摘要 / {} 个片段",
        asked.tokens_in,
        asked.tokens_out,
        summary_chars,
        highlight_count
    );
    let reasoning = asked.reasoning.trim();
    let thought = if !reasoning.is_empty() {
        clip(reasoning, 12_000)
    } else {
        format!(
            "模型没有返回单独的思考文本：应用侧先预取了视频信息（{} 条字幕）和 {} 个弹幕高能段，再直接输出初稿 JSON。\n耗时：{} ms\n输入：{} tok（缓存命中 {}）· 输出：{} tok\n输出：{} 字符",
            cue_count,
            peak_items.len(),
            elapsed_ms,
            asked.tokens_in,
            asked.tokens_cached,
            asked.tokens_out,
            asked.content.trim().chars().count()
        )
    };
    steps.push(AgentStepView {
        id: "side-think-analyze".to_string(),
        at: at_ms.saturating_add(6),
        kind: "thinking".to_string(),
        title: "快速初稿 · 模型输出 JSON".to_string(),
        meta: model.to_string(),
        state: "ok".to_string(),
        detail: think_detail,
        thinking: thought,
        arguments: clip(prompt, 12_000),
        output: clip(&asked.response, 12_000),
        tool: "deepseek".to_string(),
        ms: elapsed_ms,
        tokens: asked.tokens_in.saturating_add(asked.tokens_out),
        ..AgentStepView::default()
    });
    steps
}

/// Reconstruct the evidence tool rows from a cached bundle when the history
/// entry was created before process steps were recorded (or opened from cache
/// without a fresh model call).
fn sidebar_cached_process_steps(
    bundle: &serde_json::Value,
    model: &str,
    at_ms: i64,
) -> Vec<AgentStepView> {
    let bvid = bundle
        .get("bvid")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    if bvid.is_empty() {
        return Vec::new();
    }
    let title = bundle
        .get("title")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let up_name = bundle
        .get("up_name")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let duration_s = bundle
        .get("duration_s")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let evidence = bundle.get("evidence");
    let subtitle_cues = evidence
        .and_then(|value| value.get("subtitle_cues"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let danmaku_peaks = evidence
        .and_then(|value| value.get("danmaku_peaks"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let highlights = bundle
        .get("highlights")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let recommendations = bundle
        .get("recommendations")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let summary_chars = bundle
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .map(|text| text.trim().chars().count())
        .unwrap_or(0);
    let related_count = recommendations.len();

    let mut steps = Vec::new();
    let info_args = serde_json::json!({ "bvid": bvid, "source": "cache" });
    let info_out = serde_json::json!({
        "bvid": bvid,
        "title": title,
        "up_name": up_name,
        "duration_s": duration_s,
        "subtitle_cues": subtitle_cues,
        "cached": true,
    });
    steps.extend(sidebar_tool_steps(
        "side-tool-info",
        "读取视频信息与字幕",
        "open_video",
        &info_args,
        &info_out,
        &format!(
            "{} · {} 条字幕 · 缓存速览",
            clip(title, 60),
            subtitle_cues
        ),
        10,
        at_ms,
    ));
    let peaks_args = serde_json::json!({ "bvid": bvid, "source": "cache" });
    let peaks_out = serde_json::json!({
        "count": highlights.len(),
        "danmaku_peaks": danmaku_peaks,
        "highlights": highlights,
        "cached": true,
    });
    steps.extend(sidebar_tool_steps(
        "side-tool-peaks",
        "弹幕高能片段",
        "danmaku_peaks",
        &peaks_args,
        &peaks_out,
        &format!("{} 个高能片段 · 缓存速览", highlights.len()),
        10,
        at_ms.saturating_add(2),
    ));
    if !recommendations.is_empty() {
        let related_args = serde_json::json!({ "bvid": bvid, "source": "cache" });
        let related_out = serde_json::json!({
            "count": recommendations.len(),
            "items": recommendations,
            "cached": true,
        });
        steps.extend(sidebar_tool_steps(
            "side-tool-related",
            "相关推荐",
            "related_videos",
            &related_args,
            &related_out,
            &format!("{} 条相关推荐 · 缓存速览", recommendations.len()),
            10,
            at_ms.saturating_add(4),
        ));
    }
    steps.push(AgentStepView {
        id: "side-think-analyze".to_string(),
        at: at_ms.saturating_add(6),
        kind: "thinking".to_string(),
        title: "思考".to_string(),
        meta: model.to_string(),
        state: "ok".to_string(),
        detail: format!(
            "速览命中缓存 · {} 字摘要 / {} 个片段 / {} 条相关推荐",
            summary_chars,
            highlights.len(),
            related_count
        ),
        thinking: "命中已缓存的速览分析，本次直接复用缓存，没有重新调用模型。".to_string(),
        tool: "deepseek".to_string(),
        ..AgentStepView::default()
    });
    steps
}

/// Recover the quick-draft answer from the raw model response saved on the
/// quick process row. Older history entries overwrote their only overview
/// step with the enriched result, which lost the first simple version; this
/// reconstructs it for the two-round transcript.
fn sidebar_legacy_draft_text(steps: &[AgentStepView]) -> Option<String> {
    let raw = steps
        .iter()
        .find(|step| step.id == "side-think-analyze")?
        .output
        .trim();
    if raw.is_empty() {
        return None;
    }
    let response: serde_json::Value = serde_json::from_str(raw).ok()?;
    let content = response
        .pointer("/choices/0/message/content")?
        .as_str()?
        .trim();
    if let Some(parsed) = extract_json_object(content)
        .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
    {
        if let Some(object) = parsed.as_object() {
            let summary = sidebar_strip_disclaimers(&sidebar_clean_summary(
                object
                    .get("summary")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
            ));
            let highlights = object
                .get("clips")
                .or_else(|| object.get("highlights"))
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            if !summary.trim().is_empty() || !highlights.is_empty() {
                let render = serde_json::json!({
                    "summary": clip(&summary, 1_600),
                    "highlights": highlights,
                });
                let rendered = sidebar_overview_text(&render);
                if !rendered.trim().is_empty() {
                    return Some(rendered);
                }
            }
        }
    }
    let fallback = sidebar_strip_disclaimers(&sidebar_clean_summary(content));
    if fallback.trim().is_empty() {
        None
    } else {
        Some(clip(&fallback, 1_800))
    }
}

/// Compare persisted steps while ignoring the `at` timestamp on the overview
/// and draft assistant rows: every mutation refresh rebuilds those rows, but
/// an unchanged refresh should stay read-only.
fn sidebar_steps_same_for_history(left: &[AgentStepView], right: &[AgentStepView]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right).all(|(a, b)| {
        let mut a = a.clone();
        let mut b = b.clone();
        if a.id == "side-overview" || a.id == "side-draft" {
            a.at = 0;
            b.at = 0;
        }
        a == b
    })
}

/// Older saved prompt rows combined the retired system prompt and the user
/// prompt into one block (`【系统提示词 · 快速初稿】...【用户提示词】...`).
/// Keep only the standalone prompt text so history never shows a system row.
fn sidebar_strip_legacy_quick_prompt(text: &str) -> String {
    if let Some(index) = text.find("【用户提示词】") {
        let after = &text[index + "【用户提示词】".len()..];
        return after
            .trim_start_matches(|ch: char| matches!(ch, '\n' | '\r' | ' ' | '\t'))
            .to_string();
    }
    if text.trim_start().starts_with("【系统提示词 · 快速初稿】") {
        return String::new();
    }
    text.to_string()
}

/// Normalize saved sidebar prompt rows to the standalone two-stage prompts:
/// 初稿提示词, 定稿提示词 and 追加提示词. Returns whether anything changed.
fn sidebar_normalize_prompt_steps(steps: &mut [AgentStepView]) -> bool {
    let mut changed = false;
    for step in steps.iter_mut() {
        if step.id == "side-prompt-quick" {
            let cleaned = sidebar_strip_legacy_quick_prompt(&step.thinking);
            if step.title != "初稿提示词" {
                step.title = "初稿提示词".to_string();
                changed = true;
            }
            if step.meta != "初稿生成" {
                step.meta = "初稿生成".to_string();
                changed = true;
            }
            if cleaned != step.thinking {
                step.thinking = cleaned;
                changed = true;
            }
        } else if step.id == "side-prompt-enrich" {
            if step.title != "定稿提示词" {
                step.title = "定稿提示词".to_string();
                changed = true;
            }
            if step.meta != "定稿生成" {
                step.meta = "定稿生成".to_string();
                changed = true;
            }
        } else if step.id.starts_with("side-follow-") && step.id.ends_with("-prompt") {
            if step.title != "追加提示词" {
                step.title = "追加提示词".to_string();
                changed = true;
            }
            if step.meta != "当前内容 + 用户补充" {
                step.meta = "当前内容 + 用户补充".to_string();
                changed = true;
            }
        }
    }
    changed
}

/// Sidebar generated histories no longer carry a system prompt. Older entries
/// still store one on the agent and in their API messages; strip it on load
/// without regenerating any content.
fn sidebar_normalize_saved_history(saved: &mut SavedChat) -> bool {
    if !saved.id.starts_with("sidebar-") {
        return false;
    }
    let mut changed = false;
    if !saved.agent.system_prompt.is_empty() {
        saved.agent.system_prompt.clear();
        changed = true;
    }
    if sidebar_normalize_prompt_steps(&mut saved.agent.steps) {
        changed = true;
    }
    let before = saved.messages.len();
    saved.messages.retain(|message| {
        message.get("role").and_then(serde_json::Value::as_str) != Some("system")
    });
    if saved.messages.len() != before {
        changed = true;
    }
    changed
}

/// Insert or refresh the auto overview in a video's `生成-<视频名>` history
/// conversation. New generated histories keep the quick draft as a fixed
/// first assistant round (`side-draft`) and the Agent Loop result as the
/// second assistant round (`side-overview`). Returns `None` when nothing in
/// the persisted entry changed and no new model usage arrived.
fn apply_sidebar_overview(
    previous: Option<SavedChat>,
    bundle: &serde_json::Value,
    fallback_model: &str,
    fresh_steps: Option<Vec<AgentStepView>>,
    asked: Option<&Asked>,
    elapsed_ms: u64,
    at_ms: i64,
) -> Option<SavedChat> {
    let bvid = bundle
        .get("bvid")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    if bvid.is_empty() {
        return None;
    }
    let overview = sidebar_overview_text(bundle);
    if overview.is_empty() {
        return None;
    }
    let final_text = clip(&overview, 12_000);
    let fresh = fresh_steps.is_some();

    let prev_steps: Vec<AgentStepView> = previous
        .as_ref()
        .map(|saved| saved.agent.steps.clone())
        .unwrap_or_default();
    let old_draft_step = prev_steps
        .iter()
        .find(|step| step.id == "side-draft")
        .cloned();
    let old_overview_step = prev_steps
        .iter()
        .find(|step| step.id == "side-overview")
        .cloned();
    let old_quick_think = prev_steps
        .iter()
        .find(|step| step.id == "side-think-analyze")
        .cloned();
    let old_process_all: Vec<AgentStepView> = prev_steps
        .iter()
        .filter(|step| is_sidebar_process_step(&step.id))
        .cloned()
        .collect();
    let rest_steps: Vec<AgentStepView> = prev_steps
        .iter()
        .filter(|step| {
            !is_sidebar_process_step(&step.id)
                && step.id != "side-draft"
                && step.id != "side-overview"
        })
        .cloned()
        .collect();

    let mut was_old_draft_only = false;
    let (mut quick_process, mut enrich_process, draft_text) = if let Some(fresh_process) = fresh_steps {
        (fresh_process, Vec::new(), Some(final_text.clone()))
    } else {
        let mut quick_process: Vec<AgentStepView> = old_process_all
            .iter()
            .filter(|step| is_sidebar_quick_process_step(&step.id))
            .cloned()
            .collect();
        let enrich_process: Vec<AgentStepView> = old_process_all
            .iter()
            .filter(|step| is_sidebar_enrich_process_step(&step.id))
            .cloned()
            .collect();
        if quick_process.is_empty() {
            quick_process = sidebar_cached_process_steps(bundle, fallback_model, at_ms);
        }
        let previous_phase = previous
            .as_ref()
            .and_then(|saved| saved.sidebar_bundle.as_ref())
            .and_then(|saved| saved.get("phase"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if let Some(draft) = old_draft_step.as_ref() {
            let text = draft.thinking.trim();
            (
                quick_process,
                enrich_process,
                if text.is_empty() {
                    None
                } else {
                    Some(draft.thinking.clone())
                },
            )
        } else if let Some(old_final) = old_overview_step.as_ref() {
            let legacy_draft = sidebar_legacy_draft_text(&prev_steps);
            if previous_phase == "draft" && enrich_process.is_empty() {
                was_old_draft_only = true;
                (quick_process, enrich_process, Some(old_final.thinking.clone()))
            } else if let Some(text) = legacy_draft {
                if enrich_process.is_empty() && text.trim() == final_text.trim() {
                    was_old_draft_only = true;
                }
                (quick_process, enrich_process, Some(text))
            } else {
                (quick_process, enrich_process, None)
            }
        } else {
            (quick_process, enrich_process, None)
        }
    };
    let draft_text = draft_text
        .map(|text| clip(&text, 12_000))
        .filter(|text| !text.trim().is_empty());
    if draft_text.is_some() && !fresh {
        if !quick_process
            .iter()
            .any(|step| step.id == "side-prompt-quick")
        {
            if let Some(arguments) = old_quick_think
                .as_ref()
                .map(|step| step.arguments.trim())
                .filter(|text| !text.is_empty())
            {
                let prompt_at = old_quick_think
                    .as_ref()
                    .map(|step| step.at)
                    .unwrap_or(at_ms);
                quick_process.insert(0, sidebar_prompt_step_quick(arguments, prompt_at));
            }
        }
        if old_overview_step.is_some()
            && !was_old_draft_only
            && !enrich_process.is_empty()
            && !enrich_process
                .iter()
                .any(|step| step.id == "side-prompt-enrich")
        {
            let prompt = sidebar_enrich_fallback_prompt(bundle);
            let prompt_at = old_overview_step
                .as_ref()
                .map(|step| step.at.saturating_add(1))
                .unwrap_or(at_ms);
            enrich_process.insert(0, sidebar_prompt_step_enrich(&prompt, prompt_at));
        }
    }

    let has_mutation_step = enrich_process.iter().any(|step| {
        step.kind == "tool_call"
            && matches!(
                step.tool.as_str(),
                "overview_add"
                    | "overview_update"
                    | "overview_remove"
                    | "insight_set"
                    | "clips_set"
                    | "clip_add"
                    | "clip_update"
                    | "clip_remove"
            )
    });
    let include_final = match draft_text.as_deref() {
        None => true,
        Some(_) if fresh => false,
        Some(_) if was_old_draft_only && enrich_process.is_empty() => false,
        Some(draft) => {
            old_overview_step.is_some()
                || draft.trim() != final_text.trim()
                || has_mutation_step
        }
    };

    let draft_step: Option<AgentStepView> = draft_text.as_deref().map(|text| {
        if !fresh {
            if let Some(mut existing) = old_draft_step.clone() {
                existing.id = "side-draft".to_string();
                existing.kind = "assistant".to_string();
                existing.title = "Agent 初稿".to_string();
                existing.state = "ok".to_string();
                existing.detail = clip(&collapse_ws(text), 180);
                existing.thinking = text.to_string();
                existing.tool = "assistant".to_string();
                return existing;
            }
        }
        let (draft_ms, draft_tokens, draft_at) = if fresh {
            (
                elapsed_ms,
                asked
                    .map(|asked| asked.tokens_in.saturating_add(asked.tokens_out))
                    .unwrap_or(0),
                at_ms,
            )
        } else {
            (
                old_quick_think
                    .as_ref()
                    .map(|step| step.ms)
                    .unwrap_or(0),
                old_quick_think
                    .as_ref()
                    .map(|step| step.tokens)
                    .unwrap_or(0),
                old_quick_think
                    .as_ref()
                    .map(|step| step.at.saturating_add(1))
                    .unwrap_or(at_ms),
            )
        };
        AgentStepView {
            id: "side-draft".to_string(),
            at: draft_at,
            kind: "assistant".to_string(),
            title: "Agent 初稿".to_string(),
            state: "ok".to_string(),
            detail: clip(&collapse_ws(text), 180),
            thinking: text.to_string(),
            tool: "assistant".to_string(),
            ms: draft_ms,
            tokens: draft_tokens,
            ..AgentStepView::default()
        }
    });

    let final_step: Option<AgentStepView> = if include_final {
        let enrich_ms = enrich_process
            .iter()
            .filter(|step| step.kind == "thinking")
            .map(|step| step.ms)
            .sum::<u64>();
        let enrich_tokens = enrich_process
            .iter()
            .filter(|step| step.kind == "thinking")
            .map(|step| step.tokens)
            .sum::<u64>();
        let fallback_ms = if asked.is_some() {
            elapsed_ms
        } else {
            old_overview_step
                .as_ref()
                .map(|step| step.ms)
                .unwrap_or(0)
        };
        let fallback_tokens = if let Some(asked) = asked {
            asked.tokens_in.saturating_add(asked.tokens_out)
        } else {
            old_overview_step
                .as_ref()
                .map(|step| step.tokens)
                .unwrap_or(0)
        };
        let (step_ms, step_tokens) = if enrich_ms > 0 || enrich_tokens > 0 {
            (enrich_ms, enrich_tokens)
        } else {
            (fallback_ms, fallback_tokens)
        };
        Some(AgentStepView {
            id: "side-overview".to_string(),
            at: at_ms,
            kind: "assistant".to_string(),
            title: if draft_text.is_some() {
                "Agent 定稿".to_string()
            } else {
                "Agent".to_string()
            },
            state: "ok".to_string(),
            detail: clip(&collapse_ws(&overview), 180),
            thinking: final_text.clone(),
            tool: "assistant".to_string(),
            ms: step_ms,
            tokens: step_tokens,
            ..AgentStepView::default()
        })
    } else {
        None
    };

    let mut new_steps = quick_process;
    if let Some(step) = draft_step {
        new_steps.push(step);
    }
    new_steps.extend(enrich_process);
    if let Some(step) = final_step {
        new_steps.push(step);
    }
    new_steps.extend(rest_steps);
    sidebar_normalize_prompt_steps(&mut new_steps);

    let qa_messages: Vec<serde_json::Value> = previous
        .as_ref()
        .map(|saved| {
            saved
                .messages
                .iter()
                .skip_while(|message| {
                    message.get("role").and_then(serde_json::Value::as_str) != Some("user")
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let mut new_messages: Vec<serde_json::Value> = Vec::new();
    if let Some(draft) = draft_text.as_deref() {
        new_messages.push(serde_json::json!({ "role": "assistant", "content": draft }));
    }
    if include_final {
        new_messages.push(serde_json::json!({ "role": "assistant", "content": overview }));
    }
    new_messages.extend(qa_messages);

    let mut snapshot = bundle.clone();
    sidebar_ensure_structured(&mut snapshot);
    let steps_changed = previous
        .as_ref()
        .map(|saved| !sidebar_steps_same_for_history(&saved.agent.steps, &new_steps))
        .unwrap_or(true);
    let messages_changed = previous
        .as_ref()
        .map(|saved| saved.messages != new_messages)
        .unwrap_or(true);
    let bundle_changed = previous
        .as_ref()
        .and_then(|saved| saved.sidebar_bundle.as_ref())
        .map(|saved| saved != &snapshot)
        .unwrap_or(true);
    if !steps_changed
        && !messages_changed
        && !bundle_changed
        && asked.is_none()
        && previous.is_some()
    {
        return None;
    }

    let bundle_title = bundle
        .get("title")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let up_name = bundle
        .get("up_name")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let cover = bundle
        .get("cover")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let duration_s = bundle
        .get("duration_s")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let model = bundle
        .get("model")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(fallback_model.trim());

    let entry_id = format!("sidebar-{}", sidebar_safe_id(bvid));
    let mut saved = previous.unwrap_or_else(|| {
        let work_dir = std::env::temp_dir()
            .join("biibiagent-fish-chat")
            .join(format!("chat-{entry_id}"));
        let _ = std::fs::create_dir_all(&work_dir);
        SavedChat {
            id: entry_id.clone(),
            title: sidebar_chat_title(bundle_title),
            agent: AgentView::begin_chat(if model.is_empty() {
                fallback_model
            } else {
                model
            }),
            work_dir: work_dir.to_string_lossy().to_string(),
            session: opencode_session("sidebar"),
            ..SavedChat::default()
        }
    });
    saved.id = entry_id;
    if !bundle_title.is_empty() {
        saved.title = sidebar_chat_title(bundle_title);
    } else if saved.title.trim().is_empty() {
        saved.title = sidebar_chat_title(&saved.agent.title);
    }
    if saved.work_dir.trim().is_empty() {
        let work_dir = std::env::temp_dir()
            .join("biibiagent-fish-chat")
            .join(format!("chat-{}", saved.id));
        let _ = std::fs::create_dir_all(&work_dir);
        saved.work_dir = work_dir.to_string_lossy().to_string();
    }
    if saved.session.trim().is_empty() {
        saved.session = opencode_session("sidebar");
    }
    let video_title = if bundle_title.is_empty() {
        saved.agent.title.clone()
    } else {
        bundle_title.to_string()
    };
    let video_up = if up_name.is_empty() {
        saved.agent.up_name.clone()
    } else {
        up_name.to_string()
    };
    let video_cover = if cover.is_empty() {
        saved.agent.cover.clone()
    } else {
        cover.to_string()
    };
    {
        let agent = &mut saved.agent;
        if !model.is_empty() {
            agent.model = model.to_string();
        }
        agent.set_video(bvid, &video_title, &video_up, &video_cover, duration_s);
        agent.system_prompt.clear();
        agent.steps = new_steps;
        agent.state = "idle".to_string();
        let turns = agent
            .steps
            .iter()
            .filter(|step| step.kind == "user")
            .count();
        agent.note = if turns > 0 {
            format!("AI 陪看 · 速览 + {turns} 轮问答")
        } else if !include_final && draft_text.is_some() {
            "AI 陪看 · 快速初稿".to_string()
        } else {
            "AI 陪看 · 速览".to_string()
        };
        if let Some(asked) = asked {
            agent.tokens_in = agent.tokens_in.saturating_add(asked.tokens_in);
            agent.tokens_out = agent.tokens_out.saturating_add(asked.tokens_out);
            agent.tokens_cached = agent
                .tokens_cached
                .saturating_add(asked.tokens_cached.min(asked.tokens_in));
            agent.cost_tokens = agent
                .cost_tokens
                .saturating_add(asked.tokens_in)
                .saturating_add(asked.tokens_out);
            agent.cost_cny += asked.cost_cny;
            agent.model_ms = agent.model_ms.saturating_add(elapsed_ms);
        }
        agent.updated_at = now();
    }
    saved.messages = new_messages;
    saved.tokens_in = saved.agent.tokens_in;
    saved.tokens_out = saved.agent.tokens_out;
    saved.tokens_cached = saved.agent.tokens_cached;
    saved.cost_cny = saved.agent.cost_cny;
    saved.model_ms = saved.agent.model_ms;
    saved.sidebar_bundle = Some(snapshot);
    Some(saved)
}
fn sidebar_content_type(opened: &OpenedVideo) -> &'static str {
    let text = format!("{} {}", opened.tname, opened.title);
    if ["菜谱", "美食", "烹饪", "食谱"].iter().any(|key| text.contains(key)) {
        "recipe"
    } else if ["游戏", "攻略", "实况", "电竞"].iter().any(|key| text.contains(key)) {
        "game"
    } else if ["舞蹈", "音乐", "演奏", "舞台", "翻唱", "演唱会"].iter().any(|key| text.contains(key)) {
        "performance"
    } else if ["故事", "纪实", "解说", "纪录"].iter().any(|key| text.contains(key)) {
        "story"
    } else if ["生活", "旅行", "日常", "vlog"].iter().any(|key| text.to_ascii_lowercase().contains(key)) {
        "lifestyle"
    } else if ["资讯", "新闻", "时评", "财经"].iter().any(|key| text.contains(key)) {
        "news"
    } else if ["知识", "科普", "科技", "教育", "教程"].iter().any(|key| text.contains(key)) {
        "knowledge"
    } else {
        "other"
    }
}

fn sidebar_poster_draft(opened: &OpenedVideo, bundle: &serde_json::Value) -> poster::PosterDraft {
    let mut summary = bundle
        .get("summary")
        .and_then(serde_json::Value::as_str)
        .map(sidebar_clean_text)
        .unwrap_or_default();
    if summary.is_empty() {
        let desc = sidebar_clean_text(opened.desc.trim());
        summary = if desc.is_empty() {
            format!("《{}》的 AI 陪看画报。", clip(opened.title.trim(), 40))
        } else {
            clip(&desc, 180)
        };
    }
    let takeaways = string_items(bundle.get("takeaways"), 4, 64);
    let tags = string_items(bundle.get("tags"), 8, 24);
    let highlights = bundle
        .get("highlights")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut body = summary.clone();
    if !takeaways.is_empty() {
        body.push_str("\n\n关键要点：\n");
        for item in &takeaways {
            body.push_str(&format!("· {item}\n"));
        }
    }
    let mut blocks = vec![poster::PosterBlockDraft::Text {
        title: "先说结论".to_string(),
        text: body,
    }];
    if let Some(first) = highlights.first() {
        if opened.duration_s >= 2 {
            let start = sidebar_parse_time(first.get("start_s"))
                .unwrap_or(0.0)
                .clamp(0.0, (opened.duration_s - 1) as f64);
            let end = (start + 6.0).min(opened.duration_s as f64);
            if end - start >= 1.0 {
                let title = clip(
                    first
                        .get("title")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("关键片段")
                        .trim(),
                    48,
                );
                let reason = clip(
                    first
                        .get("reason")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .trim(),
                    140,
                );
                blocks.push(poster::PosterBlockDraft::Clip {
                    start_s: start,
                    end_s: end,
                    title: if title.is_empty() {
                        "关键片段".to_string()
                    } else {
                        title
                    },
                    text: if reason.is_empty() {
                        "这一段值得回看。".to_string()
                    } else {
                        reason
                    },
                });
            }
        }
    }
    if opened.duration_s > 1 {
        let at_s = (opened.duration_s as f64 * 0.62)
            .clamp(0.0, (opened.duration_s as f64 - 0.2).max(0.0));
        blocks.push(poster::PosterBlockDraft::Image {
            at_s,
            title: "关键画面".to_string(),
            caption: String::new(),
        });
    }
    let title = if opened.title.trim().is_empty() {
        "视频画报".to_string()
    } else {
        format!("{} · 画报", clip(opened.title.trim(), 90))
    };
    poster::PosterDraft {
        bvid: opened.bvid.clone(),
        cid: (opened.cid > 0).then_some(opened.cid),
        title,
        summary: clip(&summary, 400),
        cover_s: 1.0,
        tags,
        content_type: sidebar_content_type(opened).to_string(),
        value_note: "AI 陪看整理 · 速览与重点".to_string(),
        take: clip(&summary, 180),
        takeaways,
        actionables: Vec::new(),
        appreciation: String::new(),
        next_question: "下一条给你推什么？".to_string(),
        next_options: vec!["同主题深挖".to_string(), "换个领域".to_string()],
        probe_questions: Vec::new(),
        blocks,
    }
}

impl FishEngine {
    // -- right-strip AI companion -----------------------------------------

    fn sidebar_cache_path(&self, bvid: &str) -> PathBuf {
        let dir = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("ai_sidebar");
        dir.join(format!("{}.json", sidebar_safe_id(bvid)))
    }

    fn sidebar_pause_path(&self, bvid: &str) -> PathBuf {
        let dir = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join("ai_sidebar");
        dir.join(format!("pause-{}.json", sidebar_safe_id(bvid)))
    }

    fn sidebar_save_paused_run(&self, run: &SidebarPausedRun) {
        let bvid = run.bvid.trim();
        if bvid.is_empty() {
            return;
        }
        let path = self.sidebar_pause_path(bvid);
        if let Some(parent) = path.parent() {
            if let Err(error) = std::fs::create_dir_all(parent) {
                crate::debug_log(&format!(
                    "sidebar pause checkpoint mkdir failed bvid={bvid}: {error}"
                ));
                return;
            }
        }
        match serde_json::to_vec_pretty(run) {
            Ok(bytes) => {
                if let Err(error) = std::fs::write(&path, bytes) {
                    crate::debug_log(&format!(
                        "sidebar pause checkpoint write failed bvid={bvid}: {error}"
                    ));
                } else {
                    crate::debug_log(&format!(
                        "sidebar paused checkpoint bvid={bvid} stage={} turns={}",
                        run.stage, run.turns
                    ));
                }
            }
            Err(error) => crate::debug_log(&format!(
                "sidebar pause checkpoint encode failed bvid={bvid}: {error}"
            )),
        }
    }

    fn sidebar_load_paused_run(&self, bvid: &str) -> Option<SidebarPausedRun> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return None;
        }
        let path = self.sidebar_pause_path(bvid);
        let text = std::fs::read_to_string(&path).ok()?;
        match serde_json::from_str::<SidebarPausedRun>(&text) {
            Ok(mut run) => {
                if run.bvid.trim().is_empty() {
                    run.bvid = bvid.to_string();
                }
                if run.stage.trim().is_empty() {
                    let _ = std::fs::remove_file(&path);
                    return None;
                }
                Some(run)
            }
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    fn sidebar_has_paused_run(&self, bvid: &str) -> bool {
        self.sidebar_pause_path(bvid).is_file()
    }

    fn sidebar_delete_paused_run(&self, bvid: &str) {
        let _ = std::fs::remove_file(self.sidebar_pause_path(bvid));
    }

    pub fn sidebar_on_video_hidden(&self, bvid: &str) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        if let Ok(mut set) = self.sidebar_hidden.lock() {
            if set.len() >= 128 {
                set.clear();
            }
            set.insert(bvid.to_string());
        }
        crate::debug_log(&format!("sidebar video hidden bvid={bvid}"));
    }

    fn sidebar_on_video_visible(&self, bvid: &str) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        if let Ok(mut set) = self.sidebar_hidden.lock() {
            set.remove(bvid);
        }
    }

    fn sidebar_video_hidden(&self, bvid: &str) -> bool {
        self.sidebar_hidden
            .lock()
            .map(|set| set.contains(bvid.trim()))
            .unwrap_or(false)
    }

    /// Bundles stay queryable in memory, on disk (`ai_sidebar/<bvid>.json`),
    /// and inside the video's saved history entry. A fresh process therefore
    /// paints the last saved overview immediately, then resumes enrichment if
    /// that saved bundle was still a draft.
    fn sidebar_bundle_get(&self, bvid: &str) -> Option<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return None;
        }
        self.sidebar_bundles
            .lock()
            .ok()
            .and_then(|map| map.get(bvid).cloned())
    }

    fn sidebar_persist_bundle(&self, bvid: &str, bundle: &serde_json::Value) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        let path = self.sidebar_cache_path(bvid);
        if let Some(parent) = path.parent() {
            if let Err(error) = std::fs::create_dir_all(parent) {
                crate::debug_log(&format!(
                    "sidebar bundle cache mkdir failed bvid={bvid}: {error}"
                ));
                return;
            }
        }
        match serde_json::to_vec_pretty(bundle) {
            Ok(bytes) => {
                if let Err(error) = std::fs::write(&path, bytes) {
                    crate::debug_log(&format!(
                        "sidebar bundle cache write failed bvid={bvid}: {error}"
                    ));
                }
            }
            Err(error) => crate::debug_log(&format!(
                "sidebar bundle cache encode failed bvid={bvid}: {error}"
            )),
        }
    }

    fn sidebar_bundle_put(&self, bvid: &str, bundle: &serde_json::Value) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        if let Ok(mut map) = self.sidebar_bundles.lock() {
            if map.len() >= 64 {
                map.clear();
            }
            map.insert(bvid.to_string(), bundle.clone());
        }
        self.sidebar_persist_bundle(bvid, bundle);
    }

    fn sidebar_load_persisted_bundle_any(&self, bvid: &str) -> Option<serde_json::Value> {
        let path = self.sidebar_cache_path(bvid);
        let text = std::fs::read_to_string(&path).ok()?;
        let mut bundle: serde_json::Value = match serde_json::from_str(&text) {
            Ok(value) => value,
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                return None;
            }
        };
        if !bundle.is_object() {
            let _ = std::fs::remove_file(&path);
            return None;
        }
        sidebar_ensure_structured(&mut bundle);
        bundle["bvid"] = serde_json::Value::String(bvid.trim().to_string());
        if bundle.get("revision").and_then(serde_json::Value::as_u64).is_none() {
            bundle["revision"] = serde_json::Value::from(1);
        }
        if bundle
            .get("phase")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            bundle["phase"] = serde_json::Value::String("ready".to_string());
        }
        Some(bundle)
    }

    fn sidebar_load_persisted_bundle(&self, bvid: &str) -> Option<serde_json::Value> {
        let bundle = self.sidebar_load_persisted_bundle_any(bvid)?;
        let has_overview = bundle
            .get("overview")
            .and_then(serde_json::Value::as_array)
            .map(|items| !items.is_empty())
            .unwrap_or(false);
        let paused = bundle.get("phase").and_then(serde_json::Value::as_str) == Some("paused");
        if !has_overview && !paused {
            return None;
        }
        Some(bundle)
    }

    fn sidebar_ensure_resume_bundle(&self, bvid: &str, model: &str) -> serde_json::Value {
        if let Some(bundle) = self.sidebar_bundle_get(bvid) {
            return bundle;
        }
        if let Some(bundle) = self.sidebar_load_persisted_bundle_any(bvid) {
            if let Ok(mut map) = self.sidebar_bundles.lock() {
                if map.len() >= 64 {
                    map.clear();
                }
                map.insert(bvid.trim().to_string(), bundle.clone());
            }
            return bundle;
        }
        if let Some(bundle) = self.sidebar_bundle_from_history(bvid) {
            if let Ok(mut map) = self.sidebar_bundles.lock() {
                if map.len() >= 64 {
                    map.clear();
                }
                map.insert(bvid.trim().to_string(), bundle.clone());
            }
            return bundle;
        }
        let bundle = self.sidebar_placeholder_bundle(bvid, model, 1);
        if let Ok(mut map) = self.sidebar_bundles.lock() {
            if map.len() >= 64 {
                map.clear();
            }
            map.insert(bvid.trim().to_string(), bundle.clone());
        }
        bundle
    }

    fn sidebar_bundle_from_history(&self, bvid: &str) -> Option<serde_json::Value> {
        let entry_id = format!("sidebar-{}", sidebar_safe_id(bvid));
        let data: String = {
            let db = self.db.lock().ok()?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![entry_id],
                |row| row.get(0),
            )
            .optional()
            .ok()?
        }?;
        let saved = serde_json::from_str::<SavedChat>(&data).ok()?;
        sidebar_bundle_from_saved(&saved, bvid)
    }

    /// Claim the active enrichment marker for a fresh quick-draft generation.
    fn sidebar_claim_enrichment(&self, bvid: &str, generation: u64) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        if let Ok(mut map) = self.sidebar_enriching.lock() {
            if map.len() >= 64 {
                map.clear();
            }
            map.insert(bvid.to_string(), generation);
        }
    }

    /// Atomically start a fresh generation for resuming a saved draft. Returns
    /// `None` when another loop already owns this video.
    fn sidebar_claim_resumed_enrichment(&self, bvid: &str) -> Option<u64> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return None;
        }
        let mut map = self.sidebar_enriching.lock().ok()?;
        if map.contains_key(bvid) {
            return None;
        }
        let generation = self.sidebar_next_generation(bvid);
        map.insert(bvid.to_string(), generation);
        Some(generation)
    }

    fn sidebar_release_enrichment(&self, bvid: &str, generation: u64) {
        if let Ok(mut set) = self.sidebar_cancelled.lock() {
            set.remove(&generation);
        }
        if let Ok(mut map) = self.sidebar_enriching.lock() {
            let bvid = bvid.trim();
            if map.get(bvid).copied() == Some(generation) {
                map.remove(bvid);
            }
        }
    }

    fn sidebar_loop_active(&self, bvid: &str) -> bool {
        self.sidebar_enriching
            .lock()
            .ok()
            .map(|map| map.contains_key(bvid.trim()))
            .unwrap_or(false)
    }

    fn sidebar_queue_pending_say(&self, bvid: &str, text: &str) {
        if let Ok(mut map) = self.sidebar_pending_says.lock() {
            if map.len() >= 64 && !map.contains_key(bvid.trim()) {
                map.clear();
            }
            map.entry(bvid.trim().to_string())
                .or_default()
                .push(text.trim().to_string());
        }
    }

    fn sidebar_take_pending_says(&self, bvid: &str) -> Vec<String> {
        self.sidebar_pending_says
            .lock()
            .ok()
            .and_then(|mut map| map.remove(bvid.trim()))
            .unwrap_or_default()
    }

    fn sidebar_self_arc(&self) -> Option<Arc<FishEngine>> {
        self.self_ref
            .lock()
            .ok()
            .and_then(|slot| slot.upgrade())
    }

    fn sidebar_next_generation(&self, bvid: &str) -> u64 {
        let generation = self
            .sidebar_generation_seq
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        if let Ok(mut map) = self.sidebar_generations.lock() {
            if map.len() >= 64 {
                map.clear();
            }
            map.insert(bvid.trim().to_string(), generation);
        }
        generation
    }

    fn sidebar_generation_current(&self, bvid: &str, generation: u64) -> bool {
        if self
            .sidebar_cancelled
            .lock()
            .ok()
            .map(|set| set.contains(&generation))
            .unwrap_or(false)
        {
            return false;
        }
        self.sidebar_generations
            .lock()
            .ok()
            .and_then(|map| map.get(bvid.trim()).copied())
            == Some(generation)
    }

    /// Change `phase` and bump the revision so pollers see the transition.
    /// Returns the updated bundle, or `None` if this run was superseded.
    fn sidebar_set_phase(
        &self,
        bvid: &str,
        generation: u64,
        phase: &str,
    ) -> Option<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let mut guard = self.sidebar_bundles.lock().ok()?;
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let bundle = guard.get_mut(bvid.trim())?;
        let changed = bundle
            .get("phase")
            .and_then(serde_json::Value::as_str)
            != Some(phase);
        if changed {
            bundle["phase"] = serde_json::Value::String(phase.to_string());
            let revision = bundle
                .get("revision")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1)
                .saturating_add(1);
            bundle["revision"] = serde_json::Value::from(revision);
        }
        let snapshot = bundle.clone();
        drop(guard);
        if changed {
            self.sidebar_persist_bundle(bvid, &snapshot);
        }
        Some(snapshot)
    }

    /// Settle one paused analysis row: keep the phase at `paused` until the
    /// same video reopens, and show the paused note in history instead of
    /// treating a closed player as a failure.
    fn sidebar_settle_paused(&self, bvid: &str, generation: u64) {
        let Some(snapshot) = self.sidebar_set_phase(bvid, generation, "paused") else {
            return;
        };
        let entry_id = sidebar_entry_id(bvid);
        let snapshot_saved = snapshot.clone();
        let _ = self.sidebar_update_saved(&entry_id, true, |saved| {
            for step in saved.agent.steps.iter_mut() {
                if step.state == "running" {
                    step.state = "skipped".to_string();
                }
            }
            saved.agent.state = "idle".to_string();
            saved.agent.note = "AI 陪看 · 已暂停，回到视频后继续".to_string();
            saved.sidebar_bundle = Some(snapshot_saved.clone());
            saved.agent.updated_at = now();
            Ok(true)
        });
        self.notify_history(&entry_id);
        crate::debug_log(&format!(
            "sidebar paused bvid={bvid} generation={generation}"
        ));
    }

    /// Persist or clear a completion warning on the live bundle without changing
    /// the phase. A warning survives reloads and tells the sidebar that the
    /// quick draft/partial edits need another run.
    fn sidebar_set_agent_warning(
        &self,
        bvid: &str,
        generation: u64,
        warning: Option<&str>,
    ) -> Option<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let mut guard = self.sidebar_bundles.lock().ok()?;
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let bundle = guard.get_mut(bvid.trim())?;
        let previous = bundle
            .get("agent_warning")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let next = warning.unwrap_or("").trim().to_string();
        if previous != next {
            if next.is_empty() {
                if let Some(obj) = bundle.as_object_mut() {
                    obj.remove("agent_warning");
                }
            } else {
                bundle["agent_warning"] = serde_json::Value::String(next);
            }
            let revision = bundle
                .get("revision")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1)
                .saturating_add(1);
            bundle["revision"] = serde_json::Value::from(revision);
        }
        let snapshot = bundle.clone();
        drop(guard);
        self.sidebar_persist_bundle(bvid, &snapshot);
        Some(snapshot)
    }

    /// Apply one mutation tool call to the live bundle, persist the updated
    /// overview into the video's history conversation, and return the tool
    /// result (including the latest JSON state for the model).
    fn sidebar_mutate_bundle(
        &self,
        bvid: &str,
        generation: u64,
        tool: &str,
        args: &serde_json::Value,
    ) -> Result<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            bail!("AI 陪看分析已取消或切换了视频");
        }
        let (updated, outcome) = {
            let mut guard = self
                .sidebar_bundles
                .lock()
                .map_err(|_| anyhow!("AI 陪看数据状态不可用"))?;
            if !self.sidebar_generation_current(bvid, generation) {
                bail!("AI 陪看分析已取消或切换了视频");
            }
            let bundle = guard
                .get_mut(bvid.trim())
                .ok_or_else(|| anyhow!("当前视频的 AI 陪看数据不存在"))?;
            let outcome = sidebar_apply_mutation(bundle, tool, args)?;
            (bundle.clone(), outcome)
        };
        self.sidebar_persist_bundle(bvid, &updated);
        // The tool API only feeds the frontend bundle; conversation rows are
        // written by the Agent loop itself. Keep the cached history snapshot in
        // sync without rebuilding or reordering live steps.
        let entry_id = sidebar_entry_id(bvid);
        let snapshot = updated.clone();
        let _ = self.sidebar_update_saved(&entry_id, false, |saved| {
            if saved.sidebar_bundle.as_ref() == Some(&snapshot) {
                return Ok(false);
            }
            saved.sidebar_bundle = Some(snapshot.clone());
            Ok(true)
        });
        Ok(outcome)
    }

    async fn ask_sidebar_agent(
        &self,
        config: &EngineConfig,
        messages: &[serde_json::Value],
        tools: &serde_json::Value,
        session: &str,
        stream: Option<&mut AskStream<'_>>,
    ) -> Result<AgentAsk> {
        let streaming_requested = stream.is_some();
        let body = sidebar_agent_request(config, messages, tools, streaming_requested);
        let response = self
            .http
            .post(&config.endpoint)
            .bearer_auth(config.key.trim())
            .header("x-opencode-session", session)
            .json(&body)
            .send()
            .await
            .context("连接模型 API 失败")?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            bail!(
                "模型 API 返回 HTTP {}：{}",
                status.as_u16(),
                clip(&text, 300)
            );
        }
        let is_event_stream = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|value| value.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false);
        if streaming_requested && is_event_stream {
            return read_stream_ask(config, response, stream).await;
        }
        let text = response.text().await.context("读取模型 API 响应失败")?;
        if streaming_requested && text.trim_start().starts_with("data:") {
            return parse_stream_text_ask(config, &text, stream);
        }
        parse_ask_response(&text)
    }

    async fn ask_sidebar_agent_with_retry(
        &self,
        config: &EngineConfig,
        messages: &[serde_json::Value],
        tools: &serde_json::Value,
        session: &str,
        mut stream: Option<&mut AskStream<'_>>,
    ) -> Result<AgentAsk> {
        let mut last_error = None;
        for attempt in 0..3u32 {
            match self
                .ask_sidebar_agent(config, messages, tools, session, stream.as_deref_mut())
                .await
            {
                Ok(asked) => return Ok(asked),
                Err(error) => {
                    if attempt >= 2 || !model_error_retryable(&error) {
                        return Err(error);
                    }
                    tokio::time::sleep(Duration::from_millis(800 * (attempt as u64 + 1))).await;
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow!("模型调用失败")))
    }

    fn sidebar_chat_work_dir(&self, bvid: &str) -> PathBuf {
        let entry_id = format!("sidebar-{}", sidebar_safe_id(bvid));
        let saved_dir = self
            .db
            .lock()
            .ok()
            .and_then(|db| {
                db.query_row(
                    "SELECT data FROM chats WHERE id = ?1",
                    params![entry_id],
                    |row| row.get::<_, String>(0),
                )
                .optional()
                .ok()
                .flatten()
            })
            .and_then(|data| serde_json::from_str::<SavedChat>(&data).ok())
            .map(|saved| saved.work_dir.trim().to_string())
            .filter(|dir| !dir.is_empty());
        match saved_dir {
            Some(dir) => PathBuf::from(dir),
            None => std::env::temp_dir()
                .join("biibiagent-fish-chat")
                .join(format!("chat-{entry_id}")),
        }
    }

    /// Tool state for a sidebar Agent Loop. It starts with the current video
    /// already opened, so every tool that accepts an optional bvid defaults to
    /// the video being watched, and keeps a per-run folder for clip sheets.
    fn sidebar_agent_state(
        &self,
        opened: &OpenedVideo,
        run_tag: &str,
    ) -> Option<AgentRunState> {
        let work_dir = self
            .sidebar_chat_work_dir(&opened.bvid)
            .join("tools")
            .join(run_tag);
        if let Err(error) = std::fs::create_dir_all(&work_dir) {
            crate::debug_log(&format!(
                "sidebar tool work dir failed bvid={}: {error:#}",
                opened.bvid
            ));
            return None;
        }
        Some(AgentRunState {
            opened: Some(opened.clone()),
            movie: None,
            movie_bvid: String::new(),
            work_dir,
            clip_count: 0,
            clips: Vec::new(),
            network_bytes: 0,
            system_prompt: String::new(),
            user_prompt: String::new(),
            total_in: 0,
            total_out: 0,
            rate: None,
            no_candidates: false,
            chat: true,
        })
    }

    /// Run any main-chat tool (video_keywords, watch_clip, make_poster,
    /// knowledge, favorites, search, workspace, …) with the same executor the
    /// normal Agent conversation uses. The sync executor runs on a plain OS
    /// thread so its internal `runtime().block_on` never nests inside the
    /// async sidebar task.
    async fn sidebar_execute_general_tool(
        self: &Arc<Self>,
        session: Option<&Arc<Session>>,
        config: &EngineConfig,
        state: &mut Option<AgentRunState>,
        call: &AgentToolCall,
        step_id: &str,
    ) -> Result<AgentToolOutcome> {
        let session = session
            .ok_or_else(|| {
                anyhow!(
                    "{} 需要在线会话",
                    agent_tools::tool_label(&call.name)
                )
            })?
            .clone();
        let mut tool_state = state
            .take()
            .ok_or_else(|| anyhow!("工具运行状态不可用"))?;
        let engine = self.clone();
        let config = config.clone();
        let call = call.clone();
        let step_id = step_id.to_string();
        let (tx, rx) = futures::channel::oneshot::channel();
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                engine.execute_agent_tool_with_retry(
                    &config,
                    &session,
                    &mut tool_state,
                    &call,
                    &step_id,
                )
            }));
            let outcome = match outcome {
                Ok(result) => result,
                Err(_) => Err(anyhow!("工具调用线程异常终止")),
            };
            let _ = tx.send((tool_state, outcome));
        });
        let (tool_state, outcome) = rx
            .await
            .map_err(|_| anyhow!("工具调用线程已终止"))?;
        *state = Some(tool_state);
        outcome
    }

    /// Keep the file paths behind image keys produced by watch_clip/its
    /// contact sheets inside the persisted sidebar history entry.
    fn sidebar_capture_images(&self, saved: &mut SavedChat) {
        let keys: Vec<String> = saved
            .agent
            .steps
            .iter()
            .flat_map(|step| step.images.iter().map(|image| image.key.clone()))
            .collect();
        if keys.is_empty() {
            return;
        }
        let Ok(map) = self.agent_images.lock() else {
            return;
        };
        for key in keys {
            if let Some(path) = map.get(&key) {
                saved
                    .images
                    .entry(key)
                    .or_insert_with(|| path.to_string_lossy().to_string());
            }
        }
    }

    async fn sidebar_run_mutation_tool(
        &self,
        bvid: &str,
        generation: u64,
        call: &AgentToolCall,
    ) -> Result<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            bail!("AI 陪看分析已取消或切换了视频");
        }
        let args: serde_json::Value = if call.arguments.trim().is_empty() {
            serde_json::json!({})
        } else {
            parse_tool_arguments_lenient(&call.arguments)
                .with_context(|| format!("工具 {} 的参数不是合法 JSON", call.name))?
        };
        match call.name.as_str() {
            "overview_add"
            | "overview_update"
            | "overview_remove"
            | "insight_set"
            | "insight_add"
            | "insight_update"
            | "clips_set"
            | "clip_add"
            | "clip_update" => {
                self.sidebar_mutate_bundle(bvid, generation, &call.name, &args)
            }
            other => bail!("未知编辑工具：{other}"),
        }
    }

    fn sidebar_tool_is_mutation(name: &str) -> bool {
        matches!(
            name,
            "overview_add"
                | "overview_update"
                | "overview_remove"
                | "insight_set"
                | "insight_add"
                | "insight_update"
                | "clips_set"
                | "clip_add"
                | "clip_update"
        )
    }

    fn sidebar_load_saved_entry(&self, entry_id: &str) -> Result<Option<SavedChat>> {
        let existing = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![entry_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
        };
        existing
            .map(|data| serde_json::from_str::<SavedChat>(&data).context("读取侧栏历史失败"))
            .transpose()
    }

    fn sidebar_current_chat_id(&self) -> Option<String> {
        self.chat
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|chat| chat.id.clone()))
    }

    /// Copy a persisted sidebar transcript into the live Agent view when that
    /// conversation is the one currently open in the Agent page. The Agent page
    /// polls `fish.state` rapidly while `agent.state == "running"`, so every
    /// persisted step transition is visible live without a second transport.
    fn sidebar_sync_live(&self, saved: &SavedChat) {
        let Some(current_id) = self.sidebar_current_chat_id() else {
            return;
        };
        if current_id != saved.id {
            return;
        }
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(saved.agent.clone());
        }
        if let Ok(mut work_dir) = self.agent_work_dir.lock() {
            *work_dir = Some(PathBuf::from(&saved.work_dir));
        }
        if let Ok(mut slot) = self.chat.lock() {
            if let Some(chat) = slot.as_mut() {
                if chat.id == saved.id {
                    chat.title = saved.title.clone();
                    chat.messages = saved.messages.clone();
                }
            }
        }
        if let Ok(mut images) = self.agent_images.lock() {
            for (key, path) in &saved.images {
                images
                    .entry(key.clone())
                    .or_insert_with(|| PathBuf::from(path));
            }
        }
        if let Ok(mut db) = self.db.lock() {
            let _ = sync_chat_messages_db(&mut db, &saved.id, &saved.agent, now());
        }
    }

    /// Serialized read-modify-write for one `sidebar-*` history row. Returns
    /// the saved chat after the mutation (or `None` when the row does not
    /// exist), persists when the closure reported a change, mirrors the row to
    /// the live Agent view if it is the current conversation, and pushes a
    /// history event when `notify` is set.
    fn sidebar_update_saved<F>(
        &self,
        entry_id: &str,
        notify: bool,
        mutate: F,
    ) -> Result<Option<SavedChat>>
    where
        F: FnOnce(&mut SavedChat) -> Result<bool>,
    {
        let guard = self
            .sidebar_history_lock
            .lock()
            .map_err(|_| anyhow!("侧栏历史状态不可用"))?;
        let Some(mut saved) = self.sidebar_load_saved_entry(entry_id)? else {
            return Ok(None);
        };
        let changed = mutate(&mut saved)?;
        if changed {
            self.sidebar_capture_images(&mut saved);
            self.persist_sidebar_chat(&saved)?;
            self.sidebar_sync_live(&saved);
        }
        drop(guard);
        if changed && notify {
            self.notify_history(&saved.id);
        }
        Ok(Some(saved))
    }

    /// Insert or update one generated row in its canonical place: before the
    /// final `side-overview` row (when present) and before every follow-up
    /// (`side-user-*` / `side-follow-*` / `side-reply-*`) row, so regenerating
    /// the overview never reorders old conversational turns.
    fn sidebar_insert_generated_step(steps: &mut Vec<AgentStepView>, step: AgentStepView) -> bool {
        if let Some(existing) = steps.iter_mut().find(|item| item.id == step.id) {
            if *existing == step {
                return false;
            }
            *existing = step;
            return true;
        }
        let insert_at = steps
            .iter()
            .position(|item| item.id == "side-overview" || !is_sidebar_generated_step(&item.id))
            .unwrap_or(steps.len());
        steps.insert(insert_at, step);
        true
    }

    /// Update one thinking row in the live Agent view while model text streams
    /// in. The durable copy is written once the model turn completes, so SSE
    /// deltas stay cheap and do not spam SQLite or history reloads.
    fn sidebar_live_set_thinking(
        &self,
        entry_id: &str,
        step_id: &str,
        thinking: &str,
        detail: &str,
    ) {
        if self.sidebar_current_chat_id().as_deref() != Some(entry_id) {
            return;
        }
        let mut changed = false;
        if let Ok(mut slot) = self.agent.lock() {
            if let Some(agent) = slot.as_mut() {
                if let Some(step) = agent.steps.iter_mut().find(|step| step.id == step_id) {
                    if step.state == "running" {
                        let next_thinking = clip(thinking, 12_000);
                        let next_detail = clip(detail, 180);
                        if step.thinking != next_thinking || step.detail != next_detail {
                            step.thinking = next_thinking;
                            step.detail = next_detail;
                            agent.updated_at = now();
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            self.persist_live_agent();
        }
    }

    fn sidebar_mark_live_state(&self, bvid: &str, state: &str, note: &str) {
        let entry_id = sidebar_entry_id(bvid);
        let _ = self.sidebar_update_saved(&entry_id, true, |saved| {
            let mut changed = false;
            if saved.agent.state != state {
                saved.agent.state = state.to_string();
                changed = true;
            }
            if saved.agent.note != note {
                saved.agent.note = note.to_string();
                changed = true;
            }
            if changed {
                saved.agent.updated_at = now();
            }
            Ok(changed)
        });
    }

    /// Settle a sidebar conversation back to idle when a loop ended without a
    /// final overview refresh (e.g. the model failed). An existing idle note
    /// produced by `apply_sidebar_overview` (such as the Q&A turn count) is kept.
    fn sidebar_ensure_idle(&self, bvid: &str, fallback_note: &str) {
        let entry_id = sidebar_entry_id(bvid);
        let _ = self.sidebar_update_saved(&entry_id, true, |saved| {
            if saved.agent.state == "idle" && !saved.agent.note.trim().is_empty() {
                return Ok(false);
            }
            saved.agent.state = "idle".to_string();
            if saved.agent.note.trim().is_empty() {
                saved.agent.note = fallback_note.to_string();
            }
            saved.agent.updated_at = now();
            Ok(true)
        });
    }

    /// Persist one or more process steps into the video's generated history
    /// conversation, keeping them before the overview message so the history
    /// transcript shows the live Agent Loop tool calls in order.
    fn sidebar_append_process_steps(
        &self,
        bvid: &str,
        steps: &[AgentStepView],
        usage: Option<(u64, u64, u64, f64, u64)>,
    ) -> Result<()> {
        self.sidebar_upsert_process_steps(bvid, steps, usage, true)
    }

    /// Insert new process steps before the overview (or append them at the
    /// tail for a later conversational round) and update existing rows by id
    /// in place. This lets a running step turn into its completed reply
    /// without adding a duplicate row and pushes each transition immediately.
    fn sidebar_upsert_process_steps(
        &self,
        bvid: &str,
        steps: &[AgentStepView],
        usage: Option<(u64, u64, u64, f64, u64)>,
        before_overview: bool,
    ) -> Result<()> {
        if steps.is_empty() && usage.is_none() {
            return Ok(());
        }
        let entry_id = sidebar_entry_id(bvid);
        self.sidebar_update_saved(&entry_id, true, |saved| {
            let mut touched = false;
            let mut new_steps: Vec<AgentStepView> = Vec::new();
            for step in steps {
                if let Some(position) = saved
                    .agent
                    .steps
                    .iter()
                    .position(|existing| existing.id == step.id)
                {
                    if saved.agent.steps[position] != *step {
                        saved.agent.steps[position] = step.clone();
                        touched = true;
                    }
                } else {
                    new_steps.push(step.clone());
                }
            }
            if !new_steps.is_empty() {
                touched = true;
                if before_overview {
                    for step in new_steps {
                        Self::sidebar_insert_generated_step(&mut saved.agent.steps, step);
                    }
                } else {
                    saved.agent.steps.extend(new_steps);
                }
            }
            if let Some((tokens_in, tokens_out, tokens_cached, cost_cny, elapsed_ms)) = usage {
                touched = true;
                let agent = &mut saved.agent;
                agent.tokens_in = agent.tokens_in.saturating_add(tokens_in);
                agent.tokens_out = agent.tokens_out.saturating_add(tokens_out);
                agent.tokens_cached = agent
                    .tokens_cached
                    .saturating_add(tokens_cached.min(tokens_in));
                agent.cost_tokens = agent
                    .cost_tokens
                    .saturating_add(tokens_in)
                    .saturating_add(tokens_out);
                agent.cost_cny += cost_cny;
                agent.model_ms = agent.model_ms.saturating_add(elapsed_ms);
                saved.tokens_in = agent.tokens_in;
                saved.tokens_out = agent.tokens_out;
                saved.tokens_cached = agent.tokens_cached;
                saved.cost_cny = agent.cost_cny;
                saved.model_ms = agent.model_ms;
            }
            if touched {
                saved.agent.updated_at = now();
            }
            Ok(touched)
        })?;
        Ok(())
    }

    /// Append one conversational user / assistant bubble and its API message
    /// at the tail of the video's history entry (used by live interjections
    /// and the agent's spoken follow-up reply).
    fn sidebar_append_conversation_message(
        &self,
        bvid: &str,
        step: &AgentStepView,
        role: &str,
    ) -> Result<()> {
        let entry_id = sidebar_entry_id(bvid);
        self.sidebar_update_saved(&entry_id, true, |saved| {
            if let Some(position) = saved
                .agent
                .steps
                .iter()
                .position(|existing| existing.id == step.id)
            {
                saved.agent.steps[position] = step.clone();
            } else {
                saved.agent.steps.push(step.clone());
            }
            saved.messages.push(serde_json::json!({
                "role": role,
                "content": step.thinking,
            }));
            saved.agent.updated_at = now();
            Ok(true)
        })?;
        Ok(())
    }

    /// Spawn the background enrichment task with an RAII guard that clears
    /// the active-loop marker on every exit path.
    fn sidebar_start_enrich_task(
        self: &Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        opened: Option<OpenedVideo>,
        generation: u64,
        config: EngineConfig,
        peaks_text: Option<String>,
        resume: Option<SidebarPausedRun>,
    ) {
        struct SidebarEnrichGuard {
            engine: Arc<FishEngine>,
            bvid: String,
            generation: u64,
        }
        impl Drop for SidebarEnrichGuard {
            fn drop(&mut self) {
                self.engine
                    .sidebar_release_enrichment(&self.bvid, self.generation);
            }
        }
        let engine = self.clone();
        tokio::spawn(async move {
            let _guard = SidebarEnrichGuard {
                engine: engine.clone(),
                bvid: bvid.clone(),
                generation,
            };
            let opened = match opened {
                Some(opened) => opened,
                None => {
                    let Some(session_ref) = session.as_ref() else {
                        crate::debug_log(&format!(
                            "sidebar enrich resume missing session bvid={bvid}"
                        ));
                        return;
                    };
                    match engine.sidebar_opened_or_open(session_ref, &bvid).await {
                        Ok(opened) => opened,
                        Err(error) => {
                            crate::debug_log(&format!(
                                "sidebar enrich resume open failed bvid={bvid}: {error:#}"
                            ));
                            return;
                        }
                    }
                }
            };
            engine
                .sidebar_enrich_loop(
                    session,
                    bvid,
                    opened,
                    generation,
                    config,
                    peaks_text,
                    resume,
                )
                .await;
        });
    }

    /// Run the conversational tool-calling loop for one sidebar round. Every
    /// main-chat tool is available here, plus the sidebar JSON edit tools. Each
    /// model request and each tool call is written to history first as a
    /// running row, then updated in place with its result so the history page
    /// shows the process happening instead of receiving a finished dump.
    #[allow(clippy::too_many_arguments)]
    async fn sidebar_run_agent_turns(
        self: &Arc<Self>,
        session: Option<&Arc<Session>>,
        bvid: &str,
        generation: u64,
        config: &EngineConfig,
        messages: &mut Vec<serde_json::Value>,
        tools: &serde_json::Value,
        session_id: &str,
        step_prefix: &str,
        run_tag: &str,
        turn_offset: usize,
        stage: SidebarStage,
        agent_state: &mut Option<AgentRunState>,
        state_key: &str,
        pause_mode: &str,
        resume: Option<&SidebarPausedRun>,
        draft_text: Option<&str>,
    ) -> (usize, bool, Vec<String>, String, bool, bool) {
        let initial_stage = stage != SidebarStage::Followup;
        let entry_id = sidebar_entry_id(bvid);
        let mut turns = resume.map(|run| run.turns).unwrap_or(0);
        let mut mutated = resume.map(|run| run.mutated).unwrap_or(false);
        let mut stopped = false;
        let mut turn_log: Vec<String> = resume
            .map(|run| run.turn_log.clone())
            .unwrap_or_default();
        let mut last_content = resume
            .map(|run| run.last_content.clone())
            .unwrap_or_default();
        let mut completion_corrected = resume
            .map(|run| run.completion_corrected)
            .unwrap_or(false);
        let mut watch_clip_seen: Vec<(String, u64)> = resume
            .map(|run| run.watch_clip_seen.clone())
            .unwrap_or_default();
        loop {
            if !self.sidebar_generation_current(bvid, generation) {
                return (turns, mutated, turn_log, last_content, false, false);
            }
            if stage != SidebarStage::Followup && self.sidebar_video_hidden(bvid) {
                let checkpoint = SidebarPausedRun {
                    bvid: bvid.trim().to_string(),
                    stage: if stage == SidebarStage::Draft {
                        "draft".to_string()
                    } else {
                        pause_mode.to_string()
                    },
                    step_prefix: step_prefix.to_string(),
                    run_tag: run_tag.to_string(),
                    state_key: state_key.to_string(),
                    turn_offset,
                    turns,
                    mutated,
                    turn_log: turn_log.clone(),
                    last_content: last_content.clone(),
                    completion_corrected,
                    watch_clip_seen: watch_clip_seen.clone(),
                    messages: messages.clone(),
                    draft_text: draft_text.unwrap_or("").to_string(),
                    saved_at_ms: now_ms(),
                };
                self.sidebar_save_paused_run(&checkpoint);
                return (turns, mutated, turn_log, last_content, false, true);
            }
            let round = turn_offset + turns + 1;
            let think_id = format!("{step_prefix}-{run_tag}-t{round}-think");
            let running_think = AgentStepView {
                id: think_id.clone(),
                at: now_ms(),
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "running".to_string(),
                detail: format!(
                    "Agent 编辑 · 第 {round} 轮 · 正在调用 {} 等待回复…",
                    config.model
                ),
                thinking: "正在等待模型响应…".to_string(),
                tool: "deepseek".to_string(),
                ..AgentStepView::default()
            };
            if let Err(error) =
                self.sidebar_upsert_process_steps(bvid, &[running_think], None, initial_stage)
            {
                crate::debug_log(&format!(
                    "sidebar enrich running step persist failed bvid={bvid}: {error:#}"
                ));
            }
            let call_started = Instant::now();
            let mut live_reasoning = String::new();
            let mut live_content = String::new();
            let mut last_flush = Instant::now();
            let asked = {
                let mut on_delta = |reasoning_delta: &str, content_delta: &str| {
                    live_reasoning.push_str(reasoning_delta);
                    live_content.push_str(content_delta);
                    if last_flush.elapsed() < Duration::from_millis(60) {
                        return;
                    }
                    last_flush = Instant::now();
                    let mut thinking = live_reasoning.clone();
                    if !live_content.is_empty() {
                        if !thinking.is_empty() {
                            thinking.push_str("\n\n");
                        }
                        thinking.push_str(&live_content);
                    }
                    let latest = if !content_delta.trim().is_empty() {
                        &live_content
                    } else {
                        &live_reasoning
                    };
                    self.sidebar_live_set_thinking(
                        &entry_id,
                        &think_id,
                        &thinking,
                        &clip(&collapse_ws(latest), 180),
                    );
                };
                let mut sink = AskStream {
                    on_delta: &mut on_delta,
                };
                self.ask_sidebar_agent_with_retry(
                    config,
                    messages,
                    tools,
                    session_id,
                    Some(&mut sink),
                )
                .await
            };
            let asked = match asked {
                Ok(asked) => asked,
                Err(error) => {
                    crate::debug_log(&format!(
                        "sidebar enrich model failed bvid={bvid}: {error:#}"
                    ));
                    let failed = AgentStepView {
                        id: think_id,
                        at: now_ms(),
                        kind: "thinking".to_string(),
                        title: "思考".to_string(),
                        meta: config.model.clone(),
                        state: "failed".to_string(),
                        detail: clip(&format!("模型调用失败：{error:#}"), 180),
                        thinking: format!("模型调用失败：{error:#}"),
                        tool: "deepseek".to_string(),
                        ..AgentStepView::default()
                    };
                    let _ = self.sidebar_upsert_process_steps(
                        bvid,
                        &[failed],
                        None,
                        initial_stage,
                    );
                    break;
                }
            };
            let call_ms = call_started
                .elapsed()
                .as_millis()
                .min(u64::MAX as u128) as u64;
            if !self.sidebar_generation_current(bvid, generation) {
                return (turns, mutated, turn_log, last_content, false, false);
            }
            turns += 1;
            let mut tool_calls = asked.tool_calls.clone();
            for call in &mut tool_calls {
                if !Self::sidebar_tool_is_mutation(&call.name) {
                    sidebar_bind_tool_call_bvid(call, bvid, messages);
                }
            }
            let names: Vec<&str> = tool_calls
                .iter()
                .map(|call| call.name.as_str())
                .collect();
            let tool_summary = if names.is_empty() {
                "未调用工具".to_string()
            } else {
                names.join("、")
            };
            let reasoning = asked.reasoning.trim();
            let thought = if !reasoning.is_empty() {
                clip(reasoning, 1_200)
            } else if names.is_empty() {
                "模型没有继续调用工具，结束编辑。".to_string()
            } else {
                format!("第 {round} 轮通过工具继续：{tool_summary}")
            };
            let think_step = AgentStepView {
                id: think_id,
                at: now_ms(),
                kind: "thinking".to_string(),
                title: "思考".to_string(),
                meta: config.model.clone(),
                state: "ok".to_string(),
                detail: format!(
                    "Agent 编辑 · 第 {} 轮 · 输入 {} tok · 输出 {} tok · {}",
                    round,
                    asked.tokens_in,
                    asked.tokens_out,
                    if names.is_empty() {
                        "结束编辑".to_string()
                    } else {
                        format!("{} 个工具调用", names.len())
                    }
                ),
                thinking: thought,
                tool: "deepseek".to_string(),
                ms: call_ms,
                tokens: asked.tokens_in.saturating_add(asked.tokens_out),
                ..AgentStepView::default()
            };
            if let Err(error) = self.sidebar_upsert_process_steps(
                bvid,
                &[think_step],
                Some((
                    asked.tokens_in,
                    asked.tokens_out,
                    asked.tokens_cached,
                    asked.cost_cny,
                    call_ms,
                )),
                initial_stage,
            ) {
                crate::debug_log(&format!(
                    "sidebar enrich step persist failed bvid={bvid}: {error:#}"
                ));
            }
            turn_log.push(tool_summary);
            if tool_calls.is_empty() {
                if stage == SidebarStage::Final && sidebar_content_marks_done(&asked.content) {
                    let issues =
                        sidebar_bundle_completion_issues(self.sidebar_bundle_get(bvid).as_ref());
                    if !issues.is_empty() {
                        if !completion_corrected {
                            completion_corrected = true;
                            let duration_s = self
                                .sidebar_bundle_get(bvid)
                                .and_then(|bundle| {
                                    bundle
                                        .get("duration_s")
                                        .and_then(|value| value.as_u64())
                                })
                                .unwrap_or(0);
                            let mut correction = serde_json::json!({
                                "role": "assistant",
                                "content": asked.content,
                            });
                            if !reasoning.is_empty() {
                                correction["reasoning_content"] = serde_json::json!(asked.reasoning);
                            }
                            messages.push(correction);
                            messages.push(serde_json::json!({
                                "role": "user",
                                "content": format!(
                                    "系统检查：定稿尚未满足以下要求：{}。请立即调用所需工具补齐（速览为空用 overview_add；分段为空或未完整覆盖 0–{} 秒时先用 clips_set 提交完整 clips 数组；信息点为空用 insight_add 分批写入），全部补齐后本轮 assistant content 再写“完成”。",
                                    issues.join("、"),
                                    duration_s
                                ),
                            }));
                            continue;
                        }
                        last_content = asked.content.trim().to_string();
                        stopped = false;
                        break;
                    }
                }
                last_content = asked.content.trim().to_string();
                stopped = true;
                break;
            }
            let mut assistant = serde_json::json!({
                "role": "assistant",
                "content": asked.content,
            });
            if !asked.reasoning.trim().is_empty() {
                assistant["reasoning_content"] = serde_json::json!(asked.reasoning);
            }
            assistant["tool_calls"] = serde_json::Value::Array(
                tool_calls
                    .iter()
                    .map(|call| {
                        serde_json::json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments,
                            }
                        })
                    })
                    .collect(),
            );
            messages.push(assistant);
            compact_image_messages(messages);
            let mut image_messages: Vec<serde_json::Value> = Vec::new();
            let last_mutation_index = tool_calls
                .iter()
                .enumerate()
                .rev()
                .find(|(_, call)| Self::sidebar_tool_is_mutation(&call.name))
                .map(|(index, _)| index);
            let mut round_all_ok = true;
            for (index, call) in tool_calls.iter().enumerate() {
                if !self.sidebar_generation_current(bvid, generation) {
                    return (turns, mutated, turn_log, last_content, false, false);
                }
                let args_value = if call.arguments.trim().is_empty() {
                    serde_json::json!({})
                } else {
                    parse_tool_arguments_lenient(&call.arguments)
                        .unwrap_or_else(|_| serde_json::json!({ "raw": call.arguments }))
                };
                let prefix = format!("{step_prefix}-{run_tag}-t{round}-c{index}");
                let args_pretty = clip(&pretty_json(&args_value), 12_000);
                let is_mutation = Self::sidebar_tool_is_mutation(&call.name);
                let label = if is_mutation {
                    sidebar_tool_title(&call.name).to_string()
                } else {
                    agent_tools::tool_label(&call.name).to_string()
                };
                let running_call = AgentStepView {
                    id: format!("{prefix}-call"),
                    at: now_ms(),
                    kind: "tool_call".to_string(),
                    title: label.clone(),
                    meta: call.name.clone(),
                    state: "running".to_string(),
                    detail: clip(&collapse_ws(&args_pretty), 180),
                    arguments: args_pretty.clone(),
                    tool: call.name.clone(),
                    ..AgentStepView::default()
                };
                if let Err(error) = self.sidebar_upsert_process_steps(
                    bvid,
                    &[running_call],
                    None,
                    initial_stage,
                ) {
                    crate::debug_log(&format!(
                        "sidebar enrich running call persist failed bvid={bvid}: {error:#}"
                    ));
                }
                tokio::time::sleep(Duration::from_millis(SIDEBAR_STEP_PAUSE_MS)).await;
                if !self.sidebar_generation_current(bvid, generation) {
                    return (turns, mutated, turn_log, last_content, false, false);
                }
                let tool_started = Instant::now();
                if is_mutation {
                    let result = self
                        .sidebar_run_mutation_tool(bvid, generation, call)
                        .await;
                    let tool_ms = tool_started
                        .elapsed()
                        .as_millis()
                        .min(u64::MAX as u128) as u64;
                    if !self.sidebar_generation_current(bvid, generation) {
                        return (turns, mutated, turn_log, last_content, false, false);
                    }
                    let ok = result.is_ok();
                    if ok {
                        mutated = true;
                    } else {
                        round_all_ok = false;
                    }
                    let payload = match result {
                        Ok(value) => value,
                        Err(error) => serde_json::json!({
                            "ok": false,
                            "error": format!("{error:#}"),
                        }),
                    };
                    let keep_state = Some(index) == last_mutation_index;
                    let model_payload = sidebar_compact_mutation_payload(&payload, keep_state);
                    let detail = sidebar_tool_result_detail(&call.name, &args_value, &payload);
                    let mut steps = sidebar_tool_steps(
                        &prefix,
                        &label,
                        &call.name,
                        &args_value,
                        &model_payload,
                        &detail,
                        tool_ms,
                        now_ms(),
                    );
                    if payload.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
                        steps[0].state = "failed".to_string();
                        steps[1].state = "failed".to_string();
                    }
                    if let Err(error) = self.sidebar_upsert_process_steps(
                        bvid,
                        &steps,
                        None,
                        initial_stage,
                    ) {
                        crate::debug_log(&format!(
                            "sidebar enrich step persist failed bvid={bvid}: {error:#}"
                        ));
                    }
                    let text = clip(
                        &serde_json::to_string(&model_payload)
                            .unwrap_or_else(|_| "{\"ok\":false}".to_string()),
                        32_000,
                    );
                    messages.push(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": text,
                    }));
                } else {
                    let mut skipped_outcome: Option<AgentToolOutcome> = None;
                    if call.name == "watch_clip" {
                        match sidebar_check_watch_clip(&mut watch_clip_seen, call, bvid) {
                            SidebarWatchClipGuard::Allow => {}
                            SidebarWatchClipGuard::Duplicate(start_s) => {
                                skipped_outcome = Some(sidebar_skipped_tool_outcome(
                                    "已看过该段画面 · 跳过重复抽帧",
                                    serde_json::json!({
                                        "ok": true,
                                        "skipped": true,
                                        "duplicate": true,
                                        "note": format!(
                                            "start_s = {start_s} 的画面已经看过，不要重复请求同一段；请立即用 clips_set / insight_set / overview_* 完成修改，或结束本轮。"
                                        ),
                                    }),
                                ));
                            }
                            SidebarWatchClipGuard::Limit => {
                                skipped_outcome = Some(sidebar_skipped_tool_outcome(
                                    "已达画面抽帧上限 · 请开始写入",
                                    serde_json::json!({
                                        "ok": true,
                                        "skipped": true,
                                        "limit_reached": true,
                                        "note": format!(
                                            "watch_clip 已达到上限（最多 {SIDEBAR_WATCH_CLIP_MAX_SEGMENTS} 段不同起点）。不要继续抽帧；请基于已看过的画面、弹幕、评论和字幕立即调用 clips_set / insight_set / overview_*。"
                                        ),
                                    }),
                                ));
                            }
                        }
                    }
                    if skipped_outcome.is_none()
                        && call.name == "video_keywords"
                        && initial_stage
                        && agent_state
                            .as_ref()
                            .and_then(|state| state.opened.as_ref())
                            .map(|opened| opened.cues.is_empty() && opened.duration_s >= 600)
                            .unwrap_or(false)
                    {
                        skipped_outcome = Some(sidebar_skipped_tool_outcome(
                            "无字幕长视频 · 跳过全片关键词扫描",
                            serde_json::json!({
                                "ok": true,
                                "skipped": true,
                                "slow_scan_skipped": true,
                                "note": "当前视频没有官方字幕且时长较长，初始整理阶段已跳过全片 video_keywords 视觉扫描（很慢）。请改用 comments / danmaku 和最多 4 段不同起点的 watch_clip，随后立即用 clips_set / insight_set / overview_* 完成修改。"
                            }),
                        ));
                    }
                    let outcome = if let Some(outcome) = skipped_outcome {
                        Ok(outcome)
                    } else {
                        let bounded_call = (call.name == "watch_clip")
                            .then(|| sidebar_bounded_watch_clip_call(call));
                        let exec_call = bounded_call.as_ref().unwrap_or(call);
                        self.sidebar_execute_general_tool(
                            session,
                            config,
                            agent_state,
                            exec_call,
                            &format!("{prefix}-call"),
                        )
                        .await
                    };
                    if outcome.is_err() {
                        round_all_ok = false;
                    }
                    let tool_ms = tool_started
                        .elapsed()
                        .as_millis()
                        .min(u64::MAX as u128) as u64;
                    if !self.sidebar_generation_current(bvid, generation) {
                        return (turns, mutated, turn_log, last_content, false, false);
                    }
                    let (state_text, detail, output, images, bytes, tool_content) = match outcome
                    {
                        Ok(out) => (
                            "ok".to_string(),
                            out.summary.clone(),
                            clip(&out.output, 20_000),
                            out.images.clone(),
                            out.bytes,
                            clip(&out.content, 30_000),
                        ),
                        Err(error) => {
                            let message = format!("{error:#}");
                            let error_json = pretty_json(&serde_json::json!({
                                "ok": false,
                                "error": message,
                            }));
                            (
                                "failed".to_string(),
                                clip(&message, 240),
                                clip(&error_json, 8_000),
                                Vec::new(),
                                0,
                                clip(&error_json, 20_000),
                            )
                        }
                    };
                    let result_at = now_ms();
                    let call_step = AgentStepView {
                        id: format!("{prefix}-call"),
                        at: result_at,
                        kind: "tool_call".to_string(),
                        title: label.clone(),
                        meta: call.name.clone(),
                        state: state_text.clone(),
                        detail: clip(&collapse_ws(&args_pretty), 180),
                        arguments: args_pretty.clone(),
                        tool: call.name.clone(),
                        ..AgentStepView::default()
                    };
                    let result_step = AgentStepView {
                        id: format!("{prefix}-result"),
                        at: result_at.saturating_add(1),
                        kind: "tool_result".to_string(),
                        title: label.clone(),
                        meta: call.name.clone(),
                        state: state_text,
                        detail,
                        arguments: args_pretty.clone(),
                        output,
                        tool: call.name.clone(),
                        images: images.clone(),
                        ms: tool_ms,
                        bytes,
                        ..AgentStepView::default()
                    };
                    if let Err(error) = self.sidebar_upsert_process_steps(
                        bvid,
                        &[call_step, result_step],
                        None,
                        initial_stage,
                    ) {
                        crate::debug_log(&format!(
                            "sidebar enrich step persist failed bvid={bvid}: {error:#}"
                        ));
                    }
                    messages.push(serde_json::json!({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": tool_content,
                    }));
                    if !images.is_empty() {
                        let mut parts = vec![serde_json::json!({
                            "type": "text",
                            "text": format!(
                                "{} 的画面拼图（{} 张，按时间顺序，左上角是时间戳）。",
                                label,
                                images.len()
                            ),
                        })];
                        for image in &images {
                            if let Ok(data) = self.agent_image_data_url(&image.key) {
                                parts.push(serde_json::json!({
                                    "type": "image_url",
                                    "image_url": { "url": data, "detail": "high" }
                                }));
                            }
                        }
                        if parts.len() > 1 {
                            image_messages.push(serde_json::json!({
                                "role": "user",
                                "content": parts,
                            }));
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(70)).await;
            }
            messages.extend(image_messages);
            let round_has_overview_mutation = tool_calls.iter().any(|call| {
                matches!(
                    call.name.as_str(),
                    "overview_add" | "overview_update" | "overview_remove"
                )
            });
            let round_has_draft_mutations = stage == SidebarStage::Draft
                && round_has_overview_mutation
                && tool_calls.iter().any(|call| call.name == "clips_set");
            let early_done = stage == SidebarStage::Draft && round_has_draft_mutations;
            if initial_stage
                && round_all_ok
                && (sidebar_content_marks_done(&asked.content) || early_done)
            {
                if stage == SidebarStage::Final {
                    let issues =
                        sidebar_bundle_completion_issues(self.sidebar_bundle_get(bvid).as_ref());
                    if !issues.is_empty() {
                        if !completion_corrected {
                            completion_corrected = true;
                            let duration_s = self
                                .sidebar_bundle_get(bvid)
                                .and_then(|bundle| {
                                    bundle
                                        .get("duration_s")
                                        .and_then(|value| value.as_u64())
                                })
                                .unwrap_or(0);
                            messages.push(serde_json::json!({
                                "role": "user",
                                "content": format!(
                                    "系统检查：定稿尚未满足以下要求：{}。请立即调用所需工具补齐（速览为空用 overview_add；分段为空或未完整覆盖 0–{} 秒时先用 clips_set 提交完整 clips 数组；信息点为空用 insight_add 分批写入），全部补齐后本轮 assistant content 再写“完成”。",
                                    issues.join("、"),
                                    duration_s
                                ),
                            }));
                            continue;
                        }
                        last_content = if asked.content.trim().is_empty() {
                            "完成".to_string()
                        } else {
                            asked.content.trim().to_string()
                        };
                        stopped = false;
                        break;
                    }
                }
                last_content = if asked.content.trim().is_empty() {
                    "完成".to_string()
                } else {
                    asked.content.trim().to_string()
                };
                stopped = true;
                break;
            }
        }
        (turns, mutated, turn_log, last_content, !stopped, false)
    }

    /// Background agent loop that enriches the quick draft via JSON patch
    /// tools. One mutation is applied immediately per tool call so pollers see
    /// new content while the loop is still running, and every model turn plus
    /// tool call is recorded in the video's history conversation.
    async fn sidebar_enrich_loop(
        self: Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        opened: OpenedVideo,
        generation: u64,
        config: EngineConfig,
        peaks_text: Option<String>,
        resume: Option<SidebarPausedRun>,
    ) {
        let Some(bundle) = self.sidebar_set_phase(&bvid, generation, "enriching") else {
            return;
        };
        self.sidebar_mark_live_state(&bvid, "running", "AI 陪看 · 正在定稿…");
        let tools = sidebar_agent_tool_definitions();
        let session_id = opencode_session("sidebar_agent");
        let resume_ref = resume
            .as_ref()
            .filter(|run| run.stage == "final_enrich");
        let run_tag;
        let state_key;
        let mut messages;
        let mut agent_state;
        if let Some(checkpoint) = resume_ref {
            run_tag = checkpoint.run_tag.clone();
            state_key = if checkpoint.state_key.trim().is_empty() {
                format!("enrich-{run_tag}")
            } else {
                checkpoint.state_key.clone()
            };
            messages = checkpoint.messages.clone();
            agent_state = self.sidebar_agent_state(&opened, &state_key);
            crate::debug_log(&format!(
                "sidebar enrich resume bvid={bvid} generation={generation} turns={}",
                checkpoint.turns
            ));
        } else {
            let peaks_text = match peaks_text {
                Some(text) => text,
                None => match session.as_ref() {
                    Some(session_ref) => {
                        Self::sidebar_peaks(session_ref.as_ref(), &opened).await.0
                    }
                    None => String::new(),
                },
            };
            crate::debug_log(&format!(
                "sidebar enrich start bvid={bvid} generation={generation}"
            ));
            let enrich_input = sidebar_enrich_input(&opened, &bundle, &peaks_text);
            let prompt_step = sidebar_prompt_step_enrich(&enrich_input, now_ms());
            if let Err(error) =
                self.sidebar_upsert_process_steps(&bvid, &[prompt_step], None, true)
            {
                crate::debug_log(&format!(
                    "sidebar enrich prompt persist failed bvid={bvid}: {error:#}"
                ));
            }
            messages = vec![serde_json::json!({ "role": "user", "content": enrich_input })];
            run_tag = format!("{}-{}", generation, now_ms());
            state_key = format!("enrich-{run_tag}");
            agent_state = self.sidebar_agent_state(&opened, &state_key);
        }
        let (turns, mutated, turn_log, _last_content, incomplete, paused) = self
            .sidebar_run_agent_turns(
                session.as_ref(),
                &bvid,
                generation,
                &config,
                &mut messages,
                &tools,
                &session_id,
                "side-enrich",
                &run_tag,
                0,
                SidebarStage::Final,
                &mut agent_state,
                &state_key,
                "final_enrich",
                resume_ref,
                None,
            )
            .await;
        if !self.sidebar_generation_current(&bvid, generation) {
            return;
        }
        if paused {
            self.sidebar_settle_paused(&bvid, generation);
            return;
        }
        let remaining_issues =
            sidebar_bundle_completion_issues(self.sidebar_bundle_get(&bvid).as_ref());
        let warning = if !mutated {
            Some("Agent Loop 没有完成任何修改，当前仍为快速初稿，结果不完整；请点「重新分析」重试。".to_string())
        } else if incomplete {
            Some("Agent Loop 未正常完成（模型调用失败），结果可能不完整；请点「重新分析」重试。".to_string())
        } else if !remaining_issues.is_empty() {
            Some(format!(
                "定稿尚未补齐{}，结果不完整；请点「重新分析」重试。",
                remaining_issues.join("、")
            ))
        } else {
            None
        };
        if let Some(text) = warning.as_deref() {
            let step = AgentStepView {
                id: format!("side-enrich-warning-{run_tag}"),
                at: now_ms(),
                kind: "thinking".to_string(),
                title: "未完成".to_string(),
                meta: "系统检查".to_string(),
                state: "failed".to_string(),
                detail: text.to_string(),
                thinking: text.to_string(),
                tool: "system".to_string(),
                ..AgentStepView::default()
            };
            let _ = self.sidebar_upsert_process_steps(&bvid, &[step], None, true);
        }
        let _ = self.sidebar_set_agent_warning(&bvid, generation, warning.as_deref());
        let updated = self.sidebar_set_phase(&bvid, generation, "ready");
        let revision = updated
            .as_ref()
            .and_then(|value| value.get("revision"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let model = updated
            .as_ref()
            .and_then(|value| value.get("model"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or(&config.model)
            .to_string();
        if let Some(updated) = updated.as_ref() {
            self.sidebar_persist_bundle(&bvid, updated);
            if let Err(error) =
                self.record_sidebar_overview(updated, &model, None, None, 0)
            {
                crate::debug_log(&format!(
                    "sidebar overview persist failed: {error:#}"
                ));
            }
        }
        self.sidebar_ensure_idle(&bvid, "AI 陪看 · 速览");
        crate::debug_log(&format!(
            "sidebar enrich done bvid={bvid} turns={turns} revision={revision} mutated={mutated} calls={}",
            turn_log.join(" | ")
        ));
        self.sidebar_run_pending_followups(
            session.as_ref(),
            &opened,
            &bvid,
            generation,
            &config,
        )
        .await;
    }

    /// Drain user messages that arrived while a loop was running and run them
    /// as real follow-up rounds: tool calls update JSON live, then the agent's
    /// short conversational reply is appended to the history transcript.
    async fn sidebar_run_pending_followups(
        self: &Arc<Self>,
        session: Option<&Arc<Session>>,
        opened: &OpenedVideo,
        bvid: &str,
        generation: u64,
        config: &EngineConfig,
    ) {
        loop {
            if !self.sidebar_generation_current(bvid, generation) {
                return;
            }
            let pending = self.sidebar_take_pending_says(bvid);
            if pending.is_empty() {
                break;
            }
            for text in pending {
                if !self.sidebar_generation_current(bvid, generation) {
                    return;
                }
                let text = text.trim().to_string();
                if text.is_empty() {
                    continue;
                }
                let Some(bundle) = self.sidebar_set_phase(bvid, generation, "enriching") else {
                    return;
                };
                self.sidebar_mark_live_state(bvid, "running", "AI 陪看 · 正在处理补充…");
                let tools = sidebar_agent_tool_definitions();
                let follow_input = sidebar_followup_input(opened, &bundle, &text);
                let follow_tag = format!("{}-{}", generation, now_ms());
                let prompt_step = sidebar_prompt_step_followup(
                    &format!("side-follow-{follow_tag}-prompt"),
                    &follow_input,
                    now_ms(),
                );
                if let Err(error) = self.sidebar_upsert_process_steps(
                    bvid,
                    &[prompt_step],
                    None,
                    false,
                ) {
                    crate::debug_log(&format!(
                        "sidebar followup prompt persist failed bvid={bvid}: {error:#}"
                    ));
                }
                let mut messages = vec![serde_json::json!({ "role": "user", "content": follow_input })];
                let session_id = opencode_session("sidebar_agent");
                let mut agent_state = self.sidebar_agent_state(opened, &format!("follow-{follow_tag}"));
                let (turns, mutated, turn_log, last_content, incomplete, _paused) = self
                    .sidebar_run_agent_turns(
                        session,
                        bvid,
                        generation,
                        config,
                        &mut messages,
                        &tools,
                        &session_id,
                        "side-follow",
                        &follow_tag,
                        0,
                        SidebarStage::Followup,
                        &mut agent_state,
                        &format!("follow-{follow_tag}"),
                        "",
                        None,
                        None,
                    )
                    .await;
                if !self.sidebar_generation_current(bvid, generation) {
                    return;
                }
                let trimmed = last_content.trim();
                let reply_text = if !trimmed.is_empty() && trimmed != "完成" {
                    trimmed.to_string()
                } else if mutated {
                    "已按你的补充更新速览。".to_string()
                } else {
                    "收到。".to_string()
                };
                let reply_step = AgentStepView {
                    id: format!("side-reply-{follow_tag}-{}", now_ms()),
                    at: now_ms(),
                    kind: "assistant".to_string(),
                    title: "Agent".to_string(),
                    state: "ok".to_string(),
                    detail: clip(&collapse_ws(&reply_text), 180),
                    thinking: clip(&reply_text, 12_000),
                    tool: "assistant".to_string(),
                    ..AgentStepView::default()
                };
                if let Err(error) =
                    self.sidebar_append_conversation_message(bvid, &reply_step, "assistant")
                {
                    crate::debug_log(&format!(
                        "sidebar followup reply persist failed bvid={bvid}: {error:#}"
                    ));
                }
                if incomplete {
                    let _ = self.sidebar_set_agent_warning(
                        bvid,
                        generation,
                        Some("对话补充未正常完成（模型调用失败），结果可能未完全更新。"),
                    );
                } else if mutated {
                    let _ = self.sidebar_set_agent_warning(bvid, generation, None);
                }
                let updated = self.sidebar_set_phase(bvid, generation, "ready");
                if let Some(updated) = updated.as_ref() {
                    self.sidebar_persist_bundle(bvid, updated);
                    let model = updated
                        .get("model")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&config.model)
                        .to_string();
                    if let Err(error) =
                        self.record_sidebar_overview(updated, &model, None, None, 0)
                    {
                        crate::debug_log(&format!(
                            "sidebar overview persist failed: {error:#}"
                        ));
                    }
                }
                self.sidebar_ensure_idle(bvid, "AI 陪看 · 速览");
                crate::debug_log(&format!(
                    "sidebar followup done bvid={bvid} turns={turns} mutated={mutated} replyChars={} calls={}",
                    trimmed.chars().count(),
                    turn_log.join(" | ")
                ));
            }
        }
    }

    /// Spawn a follow-up conversation task for an interjection typed after
    /// the previous round finished.
    fn sidebar_start_followup_task(
        self: &Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        generation: u64,
        config: EngineConfig,
    ) {
        struct SidebarFollowupGuard {
            engine: Arc<FishEngine>,
            bvid: String,
            generation: u64,
        }
        impl Drop for SidebarFollowupGuard {
            fn drop(&mut self) {
                self.engine
                    .sidebar_release_enrichment(&self.bvid, self.generation);
            }
        }
        let engine = self.clone();
        tokio::spawn(async move {
            let _guard = SidebarFollowupGuard {
                engine: engine.clone(),
                bvid: bvid.clone(),
                generation,
            };
            let opened = match session.as_ref() {
                Some(session_ref) => match engine.sidebar_opened_or_open(session_ref, &bvid).await {
                    Ok(opened) => opened,
                    Err(error) => {
                        crate::debug_log(&format!(
                            "sidebar followup open failed bvid={bvid}: {error:#}"
                        ));
                        return;
                    }
                },
                None => match engine.sidebar_opened_get(&bvid) {
                    Some(opened) => opened,
                    None => {
                        crate::debug_log(&format!(
                            "sidebar followup missing opened video bvid={bvid}"
                        ));
                        return;
                    }
                },
            };
            engine
                .sidebar_run_pending_followups(
                    session.as_ref(),
                    &opened,
                    &bvid,
                    generation,
                    &config,
                )
                .await;
        });
    }

    /// Safety net for the tiny race where a message arrives just as the
    /// previous task exits: once no loop is active, adopt any pending text.
    fn sidebar_schedule_pending_watch(
        self: &Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        config: EngineConfig,
    ) {
        let engine = self.clone();
        tokio::spawn(async move {
            for _ in 0..2_400u32 {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if engine.sidebar_loop_active(&bvid) {
                    continue;
                }
                let has_pending = engine
                    .sidebar_pending_says
                    .lock()
                    .ok()
                    .and_then(|map| map.get(bvid.trim()).map(|items| !items.is_empty()))
                    .unwrap_or(false);
                if has_pending {
                    if let Some(generation) = engine.sidebar_claim_resumed_enrichment(&bvid) {
                        engine.sidebar_start_followup_task(
                            session,
                            bvid,
                            generation,
                            config,
                        );
                    }
                }
                break;
            }
        });
    }

    /// Interject a user message into a video's history conversation. The
    /// bubble is persisted and pushed immediately; an active loop picks it up
    /// when its current round completes, and an idle conversation starts a
    /// follow-up agent round that can answer and patch JSON via tools.
    pub async fn sidebar_say(
        self: &Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: &str,
        text: &str,
    ) -> Result<serde_json::Value> {
        let bvid = bvid.trim();
        let text = text.trim();
        if bvid.is_empty() {
            bail!("缺少视频 bvid");
        }
        if text.is_empty() {
            bail!("请输入内容");
        }
        let config = self.config()?;
        if config.key.trim().is_empty() {
            bail!("还没有配置模型服务，请在 设置 → 模型接入 里配置");
        }
        if self.sidebar_cached_bundle(bvid).is_none() {
            bail!("当前视频还没有 AI 陪看记录");
        }
        let seq = self.agent_step_seq.fetch_add(1, Ordering::SeqCst);
        let user_step = AgentStepView {
            id: format!("side-user-{}-{}", now_ms(), seq),
            at: now_ms(),
            kind: "user".to_string(),
            title: "你".to_string(),
            state: "ok".to_string(),
            detail: clip(&collapse_ws(text), 180),
            thinking: text.to_string(),
            tool: "user".to_string(),
            ..AgentStepView::default()
        };
        self.sidebar_append_conversation_message(bvid, &user_step, "user")?;
        self.sidebar_queue_pending_say(bvid, text);
        if self.sidebar_loop_active(bvid) {
            self.sidebar_schedule_pending_watch(session, bvid.to_string(), config);
            return Ok(serde_json::json!({ "ok": true, "queued": true, "active": true }));
        }
        if let Some(generation) = self.sidebar_claim_resumed_enrichment(bvid) {
            self.sidebar_start_followup_task(
                session,
                bvid.to_string(),
                generation,
                config,
            );
            Ok(serde_json::json!({ "ok": true, "queued": true, "active": true }))
        } else {
            self.sidebar_schedule_pending_watch(session, bvid.to_string(), config);
            Ok(serde_json::json!({ "ok": true, "queued": true, "active": true }))
        }
    }

    /// Return the cached or freshly extracted 480P first-frame preview for one
    /// AI-sidebar highlight timestamp.
    pub async fn sidebar_preview_frame(
        &self,
        session: &Session,
        bvid: &str,
        cid: u64,
        start_s: f64,
    ) -> Result<serde_json::Value> {
        let ffmpeg = self.config()?.watch.ffmpeg;
        let frame =
            crate::fishwatch::preview::sidebar_frame(session, &ffmpeg, bvid, cid, start_s).await?;
        Ok(serde_json::json!(frame))
    }

    /// Drop a video's in-memory and disk bundle so a forced refresh starts
    /// clean. The saved `生成-<视频名>` history entry is kept and can still
    /// hydrate the sidebar if no fresh draft exists yet.
    pub fn sidebar_forget_bundle(&self, bvid: &str) {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return;
        }
        if let Ok(mut map) = self.sidebar_generations.lock() {
            map.remove(bvid);
        }
        if let Ok(mut map) = self.sidebar_bundles.lock() {
            map.remove(bvid);
        }
        self.sidebar_delete_paused_run(bvid);
        let _ = std::fs::remove_file(self.sidebar_cache_path(bvid));
    }

    /// Cached right-strip bundle read by the AI sidebar when it opens. Never
    /// calls the network or the model. Resolution order: live memory, the
    /// persisted `ai_sidebar/<bvid>.json` cache, then the video's saved
    /// `生成-<视频名>` history entry (which carries the exact structured bundle
    /// or reconstructs it from the legacy rendered overview).
    pub fn sidebar_cached_bundle(&self, bvid: &str) -> Option<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return None;
        }
        if let Some(bundle) = self.sidebar_bundle_get(bvid) {
            // Older in-memory bundles need the history backfill on read.
            if bundle.get("revision").is_none() {
                let model = bundle
                    .get("model")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if let Err(error) = self.record_sidebar_overview(&bundle, model, None, None, 0) {
                    crate::debug_log(&format!("sidebar overview persist failed: {error:#}"));
                }
            }
            return Some(bundle);
        }
        if let Some(bundle) = self.sidebar_load_persisted_bundle(bvid) {
            if let Ok(mut map) = self.sidebar_bundles.lock() {
                if map.len() >= 64 {
                    map.clear();
                }
                map.insert(bvid.to_string(), bundle.clone());
            }
            return Some(bundle);
        }
        if let Some(bundle) = self.sidebar_bundle_from_history(bvid) {
            self.sidebar_bundle_put(bvid, &bundle);
            return Some(bundle);
        }
        None
    }

    fn sidebar_opened_get(&self, bvid: &str) -> Option<OpenedVideo> {
        self.sidebar_opened
            .lock()
            .ok()
            .and_then(|map| map.get(bvid.trim()).cloned())
    }

    fn sidebar_opened_put(&self, opened: &OpenedVideo) {
        if let Ok(mut map) = self.sidebar_opened.lock() {
            if map.len() >= 8 {
                map.clear();
            }
            map.insert(opened.bvid.clone(), opened.clone());
        }
    }

    async fn sidebar_opened_or_open(
        &self,
        session: &Arc<Session>,
        bvid: &str,
    ) -> Result<OpenedVideo> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少视频 bvid");
        }
        if let Some(opened) = self.sidebar_opened_get(bvid) {
            return Ok(opened);
        }
        let opened = agent_tools::open_video(session.as_ref(), &self.conclusion_gate, bvid, 0)
            .await
            .with_context(|| format!("AI 陪看读取视频信息失败：{bvid}"))?;
        self.sidebar_opened_put(&opened);
        Ok(opened)
    }

    async fn sidebar_peaks(
        session: &Session,
        opened: &OpenedVideo,
    ) -> (String, Vec<serde_json::Value>) {
        if opened.cid == 0 || opened.duration_s == 0 {
            return (String::new(), Vec::new());
        }
        let rows = session.danmaku_range(opened.cid, 0, opened.duration_s).await;
        if rows.is_empty() {
            return (String::new(), Vec::new());
        }
        let window_s = 30u64;
        let mut buckets: HashMap<u64, (usize, Vec<String>)> = HashMap::new();
        for item in rows {
            let bucket = (item.progress_ms as u64 / 1000) / window_s;
            let entry = buckets.entry(bucket).or_insert((0, Vec::new()));
            entry.0 += 1;
            if entry.1.len() < 4 {
                let text = clip(item.text.trim(), 60);
                if !text.is_empty() && !entry.1.iter().any(|existing| existing == &text) {
                    entry.1.push(text);
                }
            }
        }
        let mut peaks: Vec<(u64, usize, Vec<String>)> = buckets
            .into_iter()
            .map(|(bucket, (count, samples))| (bucket, count, samples))
            .collect();
        peaks.sort_by(|a, b| b.1.cmp(&a.1));
        let peaks: Vec<_> = peaks.into_iter().take(6).collect();
        let text = peaks
            .iter()
            .map(|(bucket, count, samples)| {
                let start = bucket * window_s;
                let end = (start + window_s).min(opened.duration_s);
                format!(
                    "- {}–{}（{}–{}s，{} 条）：{}\n",
                    mmss(start),
                    mmss(end),
                    start,
                    end,
                    count,
                    samples.join(" / ")
                )
            })
            .collect::<Vec<_>>()
            .join("");
        let items = peaks
            .iter()
            .map(|(bucket, count, samples)| {
                let start = bucket * window_s;
                serde_json::json!({
                    "at": format!("{}–{}", mmss(start), mmss((start + window_s).min(opened.duration_s))),
                    "start_s": start,
                    "danmaku_count": count,
                    "samples": samples,
                })
            })
            .collect();
        (text, items)
    }

    #[allow(dead_code)]
    async fn sidebar_related(
        &self,
        session: &Session,
        opened: &OpenedVideo,
    ) -> Vec<serde_json::Value> {
        let rows = match session.related(&opened.bvid).await {
            Ok(rows) => rows,
            Err(error) => {
                crate::debug_log(&format!(
                    "ai sidebar related failed bvid={}: {error:#}",
                    opened.bvid
                ));
                Vec::new()
            }
        };
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for video in rows {
            if video.bvid.trim().is_empty()
                || video.bvid == opened.bvid
                || !seen.insert(video.bvid.clone())
                || self.is_watched(&video.bvid).unwrap_or(false)
            {
                continue;
            }
            let why = if video.owner_mid == opened.up_mid as i64 && !video.owner.trim().is_empty() {
                "同一个 UP 主"
            } else {
                match out.len() {
                    0 => "相关推荐 · 同主题",
                    1 => "相关推荐 · 相邻话题",
                    2 => "换个角度看看",
                    _ => "相关推荐",
                }
            };
            out.push(serde_json::json!({
                "bvid": video.bvid,
                "cid": video.cid,
                "aid": video.aid,
                "title": video.title,
                "owner": video.owner,
                "cover": video.pic,
                "duration_s": video.duration,
                "why": why,
            }));
            if out.len() >= 6 {
                break;
            }
        }
        out
    }

    /// Initial placeholder bundle. It only carries video identity and the
    /// target model; every visible sidebar field (overview / clips / insights)
    /// starts empty and can only be filled by Agent tool calls.
    fn sidebar_placeholder_bundle(
        &self,
        bvid: &str,
        model: &str,
        revision: u64,
    ) -> serde_json::Value {
        serde_json::json!({
            "bvid": bvid,
            "title": "",
            "up_name": "",
            "cover": "",
            "duration_s": 0,
            "tname": "",
            "generated_at": now(),
            "model": model,
            "revision": revision.max(1),
            "phase": "draft",
            "overview": [],
            "clips": [],
            "clips_mode": SIDEBAR_CLIPS_MODE_CHAPTERS,
            "insights": sidebar_normalize_insights(&serde_json::Value::Null),
            "summary": "",
            "highlights": [],
            "tags": [],
            "recommendations": [],
            "evidence": { "subtitle_cues": 0, "danmaku_peaks": 0 },
        })
    }

    /// Create the fresh `sidebar-<bvid>` conversation row and its initial empty
    /// bundle synchronously. The first prompt row is written immediately so
    /// the Agent page shows the new conversation before any network or model
    /// request starts. Old follow-up turns are preserved after the regenerated
    /// two-stage transcript, mirroring the previous overview refresh policy.
    fn sidebar_begin_conversation(
        &self,
        bvid: &str,
        model: &str,
        previous_revision: u64,
    ) -> Result<(serde_json::Value, SavedChat)> {
        let entry_id = sidebar_entry_id(bvid);
        let _guard = self
            .sidebar_history_lock
            .lock()
            .map_err(|_| anyhow!("侧栏历史状态不可用"))?;
        let previous = self.sidebar_load_saved_entry(&entry_id)?;
        let previous_bundle_revision = previous
            .as_ref()
            .and_then(|saved| saved.sidebar_bundle.as_ref())
            .and_then(|bundle| bundle.get("revision"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let revision = previous_revision.max(previous_bundle_revision) + 1;
        let bundle = self.sidebar_placeholder_bundle(bvid, model, revision);
        let at_ms = now_ms();
        let rest_steps: Vec<AgentStepView> = previous
            .as_ref()
            .map(|saved| {
                saved
                    .agent
                    .steps
                    .iter()
                    .filter(|step| !is_sidebar_generated_step(&step.id))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let rest_messages: Vec<serde_json::Value> = previous
            .as_ref()
            .map(|saved| {
                saved
                    .messages
                    .iter()
                    .skip_while(|message| {
                        message.get("role").and_then(serde_json::Value::as_str) != Some("user")
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let mut saved = previous.unwrap_or_else(|| SavedChat {
            id: entry_id.clone(),
            title: sidebar_chat_title(""),
            work_dir: String::new(),
            session: String::new(),
            ..SavedChat::default()
        });
        if saved.title.trim().is_empty() {
            saved.title = sidebar_chat_title("");
        }
        if saved.work_dir.trim().is_empty() {
            let work_dir = std::env::temp_dir()
                .join("biibiagent-fish-chat")
                .join(format!("chat-{entry_id}"));
            let _ = std::fs::create_dir_all(&work_dir);
            saved.work_dir = work_dir.to_string_lossy().to_string();
        }
        if saved.session.trim().is_empty() {
            saved.session = opencode_session("sidebar");
        }
        let prev_agent = saved.agent.clone();
        let mut agent = AgentView::begin_chat(model);
        agent.tokens_in = prev_agent.tokens_in;
        agent.tokens_out = prev_agent.tokens_out;
        agent.tokens_cached = prev_agent.tokens_cached;
        agent.cost_tokens = prev_agent.cost_tokens;
        agent.cost_cny = prev_agent.cost_cny;
        agent.model_ms = prev_agent.model_ms;
        if !prev_agent.title.trim().is_empty() || !prev_agent.bvid.trim().is_empty() {
            agent.set_video(
                bvid,
                &prev_agent.title,
                &prev_agent.up_name,
                &prev_agent.cover,
                prev_agent.duration_s,
            );
        }
        agent.system_prompt.clear();
        agent.user_prompt.clear();
        let mut steps = Vec::with_capacity(rest_steps.len() + 1);
        steps.push(sidebar_prompt_step_quick_preparing(at_ms));
        steps.extend(rest_steps);
        agent.steps = steps;
        agent.state = "running".to_string();
        agent.note = "AI 陪看 · 正在准备当前视频…".to_string();
        agent.updated_at = now();
        saved.agent = agent;
        saved.messages = rest_messages;
        saved.tokens_in = saved.agent.tokens_in;
        saved.tokens_out = saved.agent.tokens_out;
        saved.tokens_cached = saved.agent.tokens_cached;
        saved.cost_cny = saved.agent.cost_cny;
        saved.model_ms = saved.agent.model_ms;
        saved.sidebar_bundle = Some(bundle.clone());
        self.persist_sidebar_chat(&saved)?;
        drop(_guard);
        Ok((bundle, saved))
    }

    /// Make a sidebar conversation the live Agent thread when no ordinary chat
    /// turn owns the slot. The Agent page keeps polling `fish.state` rapidly
    /// while `agent.state == "running"`, so this is what makes the conversation
    /// start and stream before the sidebar receives any tool-driven content.
    fn sidebar_install_live_chat(&self, saved: &SavedChat) {
        if self.chat_busy.load(Ordering::SeqCst) {
            return;
        }
        let work_dir = PathBuf::from(&saved.work_dir);
        let _ = std::fs::create_dir_all(&work_dir);
        let tokens_in = saved.tokens_in.max(saved.agent.tokens_in);
        let tokens_out = saved.tokens_out.max(saved.agent.tokens_out);
        let tokens_cached = saved.tokens_cached.max(saved.agent.tokens_cached);
        let cost_cny = if saved.cost_cny > 0.0 {
            saved.cost_cny
        } else {
            saved.agent.cost_cny
        };
        let model_ms = if saved.model_ms > 0 {
            saved.model_ms
        } else {
            saved.agent.model_ms
        };
        let chat = ChatSession {
            id: saved.id.clone(),
            title: saved.title.clone(),
            messages: saved.messages.clone(),
            tools: AgentRunState {
                opened: saved.opened.clone(),
                movie: None,
                movie_bvid: String::new(),
                work_dir: work_dir.clone(),
                clip_count: 0,
                clips: Vec::new(),
                network_bytes: 0,
                system_prompt: String::new(),
                user_prompt: String::new(),
                total_in: tokens_in,
                total_out: tokens_out,
                rate: None,
                no_candidates: false,
                chat: true,
            },
            work_dir: work_dir.clone(),
            session: saved.session.clone(),
            tokens_cached,
            cost_cny,
            model_ms,
        };
        if let Ok(mut slot) = self.chat.lock() {
            *slot = Some(chat);
        }
        if let Ok(mut slot) = self.live_chat_id.lock() {
            *slot = saved.id.clone();
        }
        if let Ok(mut slot) = self.agent.lock() {
            *slot = Some(saved.agent.clone());
        }
        if let Ok(mut slot) = self.agent_work_dir.lock() {
            *slot = Some(work_dir);
        }
        self.clear_agent_images();
        if let Ok(mut map) = self.agent_images.lock() {
            for (key, path) in &saved.images {
                map.insert(key.clone(), PathBuf::from(path));
            }
        }
        let current = saved
            .opened
            .as_ref()
            .map(|opened| (opened.bvid.clone(), opened.title.clone()))
            .or_else(|| {
                if saved.agent.bvid.trim().is_empty() {
                    None
                } else {
                    Some((saved.agent.bvid.clone(), saved.agent.title.clone()))
                }
            });
        self.set_current(current);
        self.publish();
    }

    /// Update the placeholder bundle with video metadata and open-video
    /// material counts once `open_video`/peaks finish. Visible content fields
    /// stay empty: only mutation tools may fill them.
    fn sidebar_update_generation_meta(
        &self,
        bvid: &str,
        generation: u64,
        opened: &OpenedVideo,
        peak_items: &[serde_json::Value],
    ) -> Option<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let mut guard = self.sidebar_bundles.lock().ok()?;
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let bundle = guard.get_mut(bvid.trim())?;
        bundle["title"] = serde_json::Value::String(opened.title.clone());
        bundle["up_name"] = serde_json::Value::String(opened.up_name.clone());
        bundle["cover"] = serde_json::Value::String(opened.cover.clone());
        bundle["duration_s"] = serde_json::Value::from(opened.duration_s);
        bundle["tname"] = serde_json::Value::String(opened.tname.clone());
        bundle["tags"] = serde_json::Value::Array(
            sidebar_clean_tags(None, &opened.tname)
                .into_iter()
                .map(serde_json::Value::String)
                .collect(),
        );
        bundle["evidence"] = serde_json::json!({
            "subtitle_cues": opened.cues.len(),
            "danmaku_peaks": peak_items.len(),
        });
        bundle["generated_at"] = serde_json::Value::from(now());
        let revision = bundle
            .get("revision")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1)
            .saturating_add(1);
        bundle["revision"] = serde_json::Value::from(revision);
        let snapshot = bundle.clone();
        drop(guard);
        self.sidebar_persist_bundle(bvid, &snapshot);
        let entry_id = sidebar_entry_id(bvid);
        let saved_snapshot = snapshot.clone();
        let opened_saved = opened.clone();
        let _ = self.sidebar_update_saved(&entry_id, true, |saved| {
            saved.title = sidebar_chat_title(&opened_saved.title);
            saved.opened = Some(opened_saved.clone());
            saved.agent.set_video(
                &opened_saved.bvid,
                &opened_saved.title,
                &opened_saved.up_name,
                &opened_saved.cover,
                opened_saved.duration_s,
            );
            saved.agent.system_prompt.clear();
            saved.sidebar_bundle = Some(saved_snapshot.clone());
            saved.agent.updated_at = now();
            Ok(true)
        });
        Some(snapshot)
    }

    fn sidebar_fail_bundle(
        &self,
        bvid: &str,
        generation: u64,
        warning: &str,
    ) -> Option<serde_json::Value> {
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let mut guard = self.sidebar_bundles.lock().ok()?;
        if !self.sidebar_generation_current(bvid, generation) {
            return None;
        }
        let bundle = guard.get_mut(bvid.trim())?;
        let phase_was_ready =
            bundle.get("phase").and_then(serde_json::Value::as_str) == Some("ready");
        if phase_was_ready {
            return None;
        }
        bundle["phase"] = serde_json::Value::String("ready".to_string());
        bundle["agent_warning"] = serde_json::Value::String(warning.to_string());
        let revision = bundle
            .get("revision")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1)
            .saturating_add(1);
        bundle["revision"] = serde_json::Value::from(revision);
        let snapshot = bundle.clone();
        drop(guard);
        self.sidebar_persist_bundle(bvid, &snapshot);
        Some(snapshot)
    }

    fn sidebar_fail_generation(
        &self,
        bvid: &str,
        generation: u64,
        entry_id: &str,
        warning: &str,
        run_tag: &str,
    ) {
        let Some(updated) = self.sidebar_fail_bundle(bvid, generation, warning) else {
            return;
        };
        let warning_text = warning.to_string();
        let step_id = format!("side-enrich-warning-{run_tag}");
        let _ = self.sidebar_update_saved(entry_id, true, |saved| {
            for step in saved.agent.steps.iter_mut() {
                if step.state == "running" {
                    step.state = "failed".to_string();
                }
            }
            let step = AgentStepView {
                id: step_id.clone(),
                at: now_ms(),
                kind: "thinking".to_string(),
                title: "未完成".to_string(),
                meta: "系统检查".to_string(),
                state: "failed".to_string(),
                detail: warning_text.clone(),
                thinking: warning_text.clone(),
                tool: "system".to_string(),
                ..AgentStepView::default()
            };
            Self::sidebar_insert_generated_step(&mut saved.agent.steps, step);
            saved.sidebar_bundle = Some(updated.clone());
            saved.agent.state = "idle".to_string();
            saved.agent.note = "AI 陪看 · 未完成".to_string();
            saved.agent.updated_at = now();
            Ok(true)
        });
    }

    fn sidebar_bvid_from_entry_id(&self, entry_id: &str) -> Option<String> {
        let suffix = entry_id.strip_prefix("sidebar-")?;
        if suffix.is_empty() {
            return None;
        }
        if let Ok(map) = self.sidebar_bundles.lock() {
            if let Some(bvid) = map.keys().find(|bvid| sidebar_safe_id(bvid) == suffix) {
                return Some(bvid.clone());
            }
        }
        if let Ok(Some(saved)) = self.sidebar_load_saved_entry(entry_id) {
            if !saved.agent.bvid.trim().is_empty() {
                return Some(saved.agent.bvid.trim().to_string());
            }
            if let Some(bvid) = saved
                .sidebar_bundle
                .as_ref()
                .and_then(|bundle| bundle.get("bvid"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|bvid| !bvid.is_empty())
            {
                return Some(bvid.to_string());
            }
        }
        Some(suffix.to_string())
    }

    /// Stop the active generation for one video immediately: mark the token
    /// cancelled so every loop check and mutation API refuses further work,
    /// finish the bundle state with a retry warning, and settle the live
    /// conversation row instead of leaving a running row behind.
    fn sidebar_cancel_active(&self, bvid: &str) -> bool {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return false;
        }
        let Some(generation) = self
            .sidebar_enriching
            .lock()
            .ok()
            .and_then(|map| map.get(bvid).copied())
        else {
            return false;
        };
        if let Ok(mut set) = self.sidebar_cancelled.lock() {
            set.insert(generation);
        }
        let warning = "已停止生成；可以点「重新分析」重试。";
        let snapshot = {
            let Ok(mut guard) = self.sidebar_bundles.lock() else {
                return true;
            };
            let Some(bundle) = guard.get_mut(bvid) else {
                return true;
            };
            let phase = bundle
                .get("phase")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if phase != "draft" && phase != "enriching" {
                None
            } else {
                bundle["phase"] = serde_json::Value::String("ready".to_string());
                bundle["agent_warning"] = serde_json::Value::String(warning.to_string());
                let revision = bundle
                    .get("revision")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1)
                    .saturating_add(1);
                bundle["revision"] = serde_json::Value::from(revision);
                let snapshot = bundle.clone();
                drop(guard);
                self.sidebar_persist_bundle(bvid, &snapshot);
                Some(snapshot)
            }
        };
        let entry_id = sidebar_entry_id(bvid);
        let _ = self.sidebar_update_saved(&entry_id, true, |saved| {
            for step in saved.agent.steps.iter_mut() {
                if step.state == "running" {
                    step.state = "skipped".to_string();
                }
            }
            if let Some(snapshot) = snapshot.clone() {
                saved.sidebar_bundle = Some(snapshot);
            }
            saved.agent.state = "idle".to_string();
            saved.agent.note = "已停止。".to_string();
            saved.agent.updated_at = now();
            Ok(true)
        });
        true
    }

    fn sidebar_spawn_paused_run(
        self: &Arc<Self>,
        session: Arc<Session>,
        bvid: String,
        generation: u64,
        config: EngineConfig,
        run: SidebarPausedRun,
    ) {
        match run.stage.as_str() {
            "draft" | "final_generation" => self.sidebar_start_generation_task(
                Some(session),
                bvid,
                generation,
                config,
                Some(run),
            ),
            _ => self.sidebar_start_enrich_task(
                Some(session),
                bvid,
                None,
                generation,
                config,
                None,
                Some(run),
            ),
        }
    }

    fn sidebar_resume_paused_task(
        self: &Arc<Self>,
        session: Arc<Session>,
        bvid: String,
        config: EngineConfig,
    ) -> bool {
        let Some(run) = self.sidebar_load_paused_run(&bvid) else {
            return false;
        };
        let Some(generation) = self.sidebar_claim_resumed_enrichment(&bvid) else {
            self.sidebar_schedule_paused_resume(session, bvid, config);
            return true;
        };
        self.sidebar_delete_paused_run(&bvid);
        self.sidebar_spawn_paused_run(session, bvid, generation, config, run);
        true
    }

    fn sidebar_schedule_paused_resume(
        self: &Arc<Self>,
        session: Arc<Session>,
        bvid: String,
        config: EngineConfig,
    ) {
        let engine = self.clone();
        tokio::spawn(async move {
            for _ in 0..2_400u32 {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if engine.sidebar_video_hidden(&bvid) {
                    return;
                }
                if engine.sidebar_loop_active(&bvid) {
                    continue;
                }
                let Some(run) = engine.sidebar_load_paused_run(&bvid) else {
                    return;
                };
                let Some(generation) = engine.sidebar_claim_resumed_enrichment(&bvid) else {
                    continue;
                };
                engine.sidebar_delete_paused_run(&bvid);
                engine.sidebar_spawn_paused_run(
                    session.clone(),
                    bvid.clone(),
                    generation,
                    config.clone(),
                    run,
                );
                return;
            }
        });
    }

    fn sidebar_start_generation_task(
        self: &Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        generation: u64,
        config: EngineConfig,
        resume: Option<SidebarPausedRun>,
    ) {
        struct SidebarGenerationGuard {
            engine: Arc<FishEngine>,
            bvid: String,
            generation: u64,
        }
        impl Drop for SidebarGenerationGuard {
            fn drop(&mut self) {
                self.engine
                    .sidebar_release_enrichment(&self.bvid, self.generation);
            }
        }
        let engine = self.clone();
        tokio::spawn(async move {
            let _guard = SidebarGenerationGuard {
                engine: engine.clone(),
                bvid: bvid.clone(),
                generation,
            };
            engine
                .sidebar_generation_loop(session, bvid, generation, config, resume)
                .await;
        });
    }

    /// Background two-stage Agent conversation for one video. Every row and
    /// every sidebar content change is produced inside this conversation:
    /// 1) the draft stage writes overview + rough full-video clips through
    ///    `overview_add` / `clips_set` tools,
    /// 2) after the `Agent 初稿` assistant row, the finalize stage uses the
    ///    full tool set and rewrites the complete sidebar through tools.
    async fn sidebar_generation_loop(
        self: Arc<Self>,
        session: Option<Arc<Session>>,
        bvid: String,
        generation: u64,
        config: EngineConfig,
        resume: Option<SidebarPausedRun>,
    ) {
        if resume.is_none() {
            self.sidebar_delete_paused_run(&bvid);
        }
        let entry_id = sidebar_entry_id(&bvid);
        crate::debug_log(&format!(
            "sidebar generation start bvid={bvid} generation={generation}"
        ));
        let Some(session_ref) = session.as_ref() else {
            self.sidebar_fail_generation(
                &bvid,
                generation,
                &entry_id,
                "读取视频信息失败：缺少在线会话，请点「重新分析」重试。",
                "open",
            );
            return;
        };
        if !self.sidebar_generation_current(&bvid, generation) {
            return;
        }
        let opened = match self.sidebar_opened_or_open(session_ref, &bvid).await {
            Ok(opened) => opened,
            Err(error) => {
                self.sidebar_fail_generation(
                    &bvid,
                    generation,
                    &entry_id,
                    &format!("读取视频信息失败：{error:#}；请点「重新分析」重试。"),
                    "open",
                );
                return;
            }
        };
        if !self.sidebar_generation_current(&bvid, generation) {
            return;
        }
        let is_resume_final = resume
            .as_ref()
            .map(|run| run.stage == "final_generation")
            .unwrap_or(false);
        let tools = sidebar_agent_tool_definitions();
        let session_id_draft = opencode_session("sidebar_draft");
        let session_id_final = opencode_session("sidebar_agent");
        let mut draft_turns = 0usize;
        let mut draft_text = resume
            .as_ref()
            .map(|run| run.draft_text.clone())
            .unwrap_or_default();
        let mut peaks_text = String::new();
        if !is_resume_final {
            let draft_resume = resume.as_ref().filter(|run| run.stage == "draft");
            let draft_tag;
            let draft_state_key;
            let mut messages;
            let mut agent_state;
            if let Some(checkpoint) = draft_resume {
                draft_tag = checkpoint.run_tag.clone();
                draft_state_key = if checkpoint.state_key.trim().is_empty() {
                    format!("draft-{draft_tag}")
                } else {
                    checkpoint.state_key.clone()
                };
                messages = checkpoint.messages.clone();
                agent_state = self.sidebar_agent_state(&opened, &draft_state_key);
                peaks_text = Self::sidebar_peaks(session_ref.as_ref(), &opened).await.0;
                crate::debug_log(&format!(
                    "sidebar draft resume bvid={bvid} generation={generation} turns={}",
                    checkpoint.turns
                ));
            } else {
                let (peaks, peak_items) =
                    Self::sidebar_peaks(session_ref.as_ref(), &opened).await;
                peaks_text = peaks;
                if !self.sidebar_generation_current(&bvid, generation) {
                    return;
                }
                if self
                    .sidebar_update_generation_meta(&bvid, generation, &opened, &peak_items)
                    .is_none()
                {
                    return;
                }
                let draft_prompt = sidebar_quick_prompt(&opened, &peaks_text);
                let quick_prompt = sidebar_prompt_step_quick(&draft_prompt, now_ms());
                if let Err(error) =
                    self.sidebar_upsert_process_steps(&bvid, &[quick_prompt], None, true)
                {
                    crate::debug_log(&format!(
                        "sidebar draft prompt persist failed bvid={bvid}: {error:#}"
                    ));
                }
                messages = vec![serde_json::json!({ "role": "user", "content": draft_prompt })];
                draft_tag = format!("{}-{}", generation, now_ms());
                draft_state_key = format!("draft-{draft_tag}");
                agent_state = self.sidebar_agent_state(&opened, &draft_state_key);
            }
            let (turns, mutated, turn_log, _last, incomplete, paused) = self
                .sidebar_run_agent_turns(
                    session.as_ref(),
                    &bvid,
                    generation,
                    &config,
                    &mut messages,
                    &tools,
                    &session_id_draft,
                    "side-draft",
                    &draft_tag,
                    0,
                    SidebarStage::Draft,
                    &mut agent_state,
                    &draft_state_key,
                    "draft",
                    draft_resume,
                    None,
                )
                .await;
            if !self.sidebar_generation_current(&bvid, generation) {
                return;
            }
            if paused {
                self.sidebar_settle_paused(&bvid, generation);
                return;
            }
            let draft_mutated = mutated;
            let draft_incomplete = incomplete;
            draft_turns = turns;
            let bundle = self
                .sidebar_bundle_get(&bvid)
                .unwrap_or_else(|| self.sidebar_placeholder_bundle(&bvid, &config.model, 1));
            let has_overview = bundle
                .get("overview")
                .and_then(serde_json::Value::as_array)
                .map(|items| !items.is_empty())
                .unwrap_or(false);
            if !has_overview || !draft_mutated {
                let warning = if draft_incomplete {
                    "初稿生成未正常完成（模型调用失败），当前没有写入速览；请点「重新分析」重试。"
                } else {
                    "初稿没有通过工具写入速览与分段，当前结果不完整；请点「重新分析」重试。"
                };
                self.sidebar_fail_generation(
                    &bvid,
                    generation,
                    &entry_id,
                    warning,
                    &format!("draft-{draft_tag}"),
                );
                crate::debug_log(&format!(
                    "sidebar draft incomplete bvid={bvid} turns={draft_turns} mutated={draft_mutated} calls={}",
                    turn_log.join(" | ")
                ));
                return;
            }
            draft_text = clip(&sidebar_overview_text(&bundle), 12_000);
            let draft_text_saved = draft_text.clone();
            if let Err(error) = self.sidebar_update_saved(&entry_id, true, |saved| {
                let draft_ms = saved
                    .agent
                    .steps
                    .iter()
                    .filter(|step| step.kind == "thinking" && step.id.starts_with("side-draft-"))
                    .map(|step| step.ms)
                    .sum::<u64>();
                let draft_tokens = saved
                    .agent
                    .steps
                    .iter()
                    .filter(|step| step.kind == "thinking" && step.id.starts_with("side-draft-"))
                    .map(|step| step.tokens)
                    .sum::<u64>();
                let step = AgentStepView {
                    id: "side-draft".to_string(),
                    at: now_ms(),
                    kind: "assistant".to_string(),
                    title: "Agent 初稿".to_string(),
                    state: "ok".to_string(),
                    detail: clip(&collapse_ws(&draft_text_saved), 180),
                    thinking: draft_text_saved.clone(),
                    tool: "assistant".to_string(),
                    ms: draft_ms,
                    tokens: draft_tokens,
                    ..AgentStepView::default()
                };
                Self::sidebar_insert_generated_step(&mut saved.agent.steps, step);
                let insert_at = saved
                    .messages
                    .iter()
                    .position(|message| {
                        message.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    })
                    .unwrap_or(saved.messages.len());
                saved.messages.insert(
                    insert_at,
                    serde_json::json!({ "role": "assistant", "content": draft_text_saved }),
                );
                saved.agent.updated_at = now();
                Ok(true)
            }) {
                crate::debug_log(&format!(
                    "sidebar draft row persist failed bvid={bvid}: {error:#}"
                ));
            }
        }
        let Some(bundle) = self.sidebar_set_phase(&bvid, generation, "enriching") else {
            return;
        };
        self.sidebar_mark_live_state(&bvid, "running", "AI 陪看 · 正在定稿…");
        let final_resume = resume
            .as_ref()
            .filter(|run| run.stage == "final_generation");
        let final_tag;
        let final_state_key;
        let mut messages;
        let mut agent_state;
        if let Some(checkpoint) = final_resume {
            final_tag = checkpoint.run_tag.clone();
            final_state_key = if checkpoint.state_key.trim().is_empty() {
                format!("final-{final_tag}")
            } else {
                checkpoint.state_key.clone()
            };
            messages = checkpoint.messages.clone();
            agent_state = self.sidebar_agent_state(&opened, &final_state_key);
            if draft_text.is_empty() && !checkpoint.draft_text.is_empty() {
                draft_text = checkpoint.draft_text.clone();
            }
            crate::debug_log(&format!(
                "sidebar final resume bvid={bvid} generation={generation} turns={}",
                checkpoint.turns
            ));
        } else {
            let enrich_input = sidebar_enrich_input(&opened, &bundle, &peaks_text);
            let prompt_enrich = sidebar_prompt_step_enrich(&enrich_input, now_ms());
            if let Err(error) =
                self.sidebar_upsert_process_steps(&bvid, &[prompt_enrich], None, true)
            {
                crate::debug_log(&format!(
                    "sidebar final prompt persist failed bvid={bvid}: {error:#}"
                ));
            }
            messages = vec![serde_json::json!({ "role": "user", "content": enrich_input })];
            final_tag = format!("{}-{}", generation, now_ms());
            final_state_key = format!("final-{final_tag}");
            agent_state = self.sidebar_agent_state(&opened, &final_state_key);
        }
        let (turns, mutated, turn_log, _last_content, incomplete, paused) = self
            .sidebar_run_agent_turns(
                session.as_ref(),
                &bvid,
                generation,
                &config,
                &mut messages,
                &tools,
                &session_id_final,
                "side-enrich",
                &final_tag,
                0,
                SidebarStage::Final,
                &mut agent_state,
                &final_state_key,
                "final_generation",
                final_resume,
                Some(&draft_text),
            )
            .await;
        if !self.sidebar_generation_current(&bvid, generation) {
            return;
        }
        if paused {
            self.sidebar_settle_paused(&bvid, generation);
            return;
        }
        let remaining_issues =
            sidebar_bundle_completion_issues(self.sidebar_bundle_get(&bvid).as_ref());
        let warning = if !mutated {
            Some("Agent Loop 没有完成任何修改，当前仍为快速初稿，结果不完整；请点「重新分析」重试。".to_string())
        } else if incomplete {
            Some("Agent Loop 未正常完成（模型调用失败），结果可能不完整；请点「重新分析」重试。".to_string())
        } else if !remaining_issues.is_empty() {
            Some(format!(
                "定稿尚未补齐{}，结果不完整；请点「重新分析」重试。",
                remaining_issues.join("、")
            ))
        } else {
            None
        };
        if let Some(text) = warning.as_deref() {
            let step = AgentStepView {
                id: format!("side-enrich-warning-{final_tag}"),
                at: now_ms(),
                kind: "thinking".to_string(),
                title: "未完成".to_string(),
                meta: "系统检查".to_string(),
                state: "failed".to_string(),
                detail: text.to_string(),
                thinking: text.to_string(),
                tool: "system".to_string(),
                ..AgentStepView::default()
            };
            let _ = self.sidebar_upsert_process_steps(&bvid, &[step], None, true);
        }
        let _ = self.sidebar_set_agent_warning(&bvid, generation, warning.as_deref());
        let Some(updated) = self.sidebar_set_phase(&bvid, generation, "ready") else {
            return;
        };
        self.sidebar_persist_bundle(&bvid, &updated);
        let model = updated
            .get("model")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(&config.model)
            .to_string();
        let final_text = clip(&sidebar_overview_text(&updated), 12_000);
        let include_final = mutated || final_text.trim() != draft_text.trim();
        let warning_saved = warning.is_some();
        let bundle_snapshot = updated.clone();
        let model_saved = model.clone();
        let final_text_saved = final_text.clone();
        if let Err(error) = self.sidebar_update_saved(&entry_id, true, |saved| {
            let enrich_ms = saved
                .agent
                .steps
                .iter()
                .filter(|step| step.kind == "thinking" && step.id.starts_with("side-enrich-"))
                .map(|step| step.ms)
                .sum::<u64>();
            let enrich_tokens = saved
                .agent
                .steps
                .iter()
                .filter(|step| step.kind == "thinking" && step.id.starts_with("side-enrich-"))
                .map(|step| step.tokens)
                .sum::<u64>();
            if include_final {
                let step = AgentStepView {
                    id: "side-overview".to_string(),
                    at: now_ms(),
                    kind: "assistant".to_string(),
                    title: "Agent 定稿".to_string(),
                    state: "ok".to_string(),
                    detail: clip(&collapse_ws(&final_text_saved), 180),
                    thinking: final_text_saved.clone(),
                    tool: "assistant".to_string(),
                    ms: enrich_ms,
                    tokens: enrich_tokens,
                    ..AgentStepView::default()
                };
                Self::sidebar_insert_generated_step(&mut saved.agent.steps, step);
                let insert_at = saved
                    .messages
                    .iter()
                    .position(|message| {
                        message.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    })
                    .unwrap_or(saved.messages.len());
                saved.messages.insert(
                    insert_at,
                    serde_json::json!({ "role": "assistant", "content": final_text_saved }),
                );
            }
            if !model_saved.trim().is_empty() {
                saved.agent.model = model_saved.clone();
            }
            saved.agent.system_prompt.clear();
            saved.agent.state = "idle".to_string();
            saved.agent.note = if warning_saved {
                "AI 陪看 · 部分完成".to_string()
            } else {
                "AI 陪看 · 速览".to_string()
            };
            saved.agent.updated_at = now();
            saved.sidebar_bundle = Some(bundle_snapshot.clone());
            saved.tokens_in = saved.agent.tokens_in;
            saved.tokens_out = saved.agent.tokens_out;
            saved.tokens_cached = saved.agent.tokens_cached;
            saved.cost_cny = saved.agent.cost_cny;
            saved.model_ms = saved.agent.model_ms;
            Ok(true)
        }) {
            crate::debug_log(&format!(
                "sidebar final row persist failed bvid={bvid}: {error:#}"
            ));
        }
        crate::debug_log(&format!(
            "sidebar generation done bvid={bvid} draftTurns={draft_turns} finalTurns={turns} mutated={mutated} calls={}",
            turn_log.join(" | ")
        ));
        self.sidebar_run_pending_followups(
            session.as_ref(),
            &opened,
            &bvid,
            generation,
            &config,
        )
        .await;
    }

    /// Start (or resume/focus) the conversation behind the AI sidebar when a
    /// video is opened. A fresh video returns immediately after creating the
    /// `sidebar-<bvid>` conversation and spawning the Agent loop; the sidebar
    /// itself only ever shows what Agent tool calls have written into the
    /// frontend bundle.
    pub async fn sidebar_analyze(
        self: &Arc<Self>,
        session: Arc<Session>,
        bvid: &str,
        force: bool,
    ) -> Result<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少视频 bvid");
        }
        let config = self.config()?;
        if config.key.trim().is_empty() {
            bail!("还没有配置模型服务，请在 设置 → 模型接入 里配置");
        }
        let bvid = bvid.to_string();
        self.sidebar_on_video_visible(&bvid);
        let focus_saved_conversation = |engine: &Arc<FishEngine>| {
            if engine.chat_busy.load(Ordering::SeqCst) {
                return;
            }
            let entry_id = sidebar_entry_id(&bvid);
            if engine.select_chat(&entry_id).is_ok() {
                // Push one history event so the Agent page reloads its chat
                // list and follows the backend's current conversation.
                engine.notify_history(&entry_id);
            }
        };
        if !force && self.sidebar_has_paused_run(&bvid) {
            let bundle = self.sidebar_ensure_resume_bundle(&bvid, &config.model);
            self.sidebar_resume_paused_task(session.clone(), bvid.clone(), config.clone());
            focus_saved_conversation(self);
            return Ok(bundle);
        }
        if !force {
            if let Some(cached) = self.sidebar_cached_bundle(&bvid) {
                let phase = cached
                    .get("phase")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("ready");
                if phase == "ready" {
                    let model = cached
                        .get("model")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&config.model);
                    if let Err(error) =
                        self.record_sidebar_overview(&cached, model, None, None, 0)
                    {
                        crate::debug_log(&format!(
                            "sidebar overview persist failed: {error:#}"
                        ));
                    }
                    focus_saved_conversation(self);
                    return Ok(cached);
                }
                if self.sidebar_loop_active(&bvid)
                    || (phase == "paused" && self.sidebar_has_paused_run(&bvid))
                {
                    focus_saved_conversation(self);
                    return Ok(cached);
                }
            }
        }
        let _guard = loop {
            if !force {
                let another_inflight = self
                    .sidebar_inflight
                    .lock()
                    .map(|list| list.iter().any(|item| item == &bvid))
                    .unwrap_or(false);
                if !another_inflight {
                    if self.sidebar_has_paused_run(&bvid) {
                        let bundle = self.sidebar_ensure_resume_bundle(&bvid, &config.model);
                        self.sidebar_resume_paused_task(
                            session.clone(),
                            bvid.clone(),
                            config.clone(),
                        );
                        focus_saved_conversation(self);
                        return Ok(bundle);
                    }
                    if let Some(cached) = self.sidebar_cached_bundle(&bvid) {
                        let phase = cached
                            .get("phase")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("ready");
                        if phase == "ready" {
                            let model = cached
                                .get("model")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or(&config.model);
                            if let Err(error) =
                                self.record_sidebar_overview(&cached, model, None, None, 0)
                            {
                                crate::debug_log(&format!(
                                    "sidebar overview persist failed: {error:#}"
                                ));
                            }
                            focus_saved_conversation(self);
                            return Ok(cached);
                        }
                        if self.sidebar_loop_active(&bvid)
                            || (phase == "paused" && self.sidebar_has_paused_run(&bvid))
                        {
                            focus_saved_conversation(self);
                            return Ok(cached);
                        }
                        if (phase == "enriching" || phase == "paused")
                            && self
                                .sidebar_bundle_get(&bvid)
                                .map(|bundle| !sidebar_overview_text(&bundle).trim().is_empty())
                                .unwrap_or(false)
                        {
                            if let Some(generation) =
                                self.sidebar_claim_resumed_enrichment(&bvid)
                            {
                                if let Some(engine) = self.sidebar_self_arc() {
                                    engine.sidebar_start_enrich_task(
                                        Some(session.clone()),
                                        bvid.clone(),
                                        None,
                                        generation,
                                        config.clone(),
                                        None,
                                        None,
                                    );
                                }
                                focus_saved_conversation(self);
                            }
                            return Ok(cached);
                        }
                    }
                }
            }
            let acquired = match self.sidebar_inflight.lock() {
                Ok(mut list) => {
                    if list.iter().any(|item| item == &bvid) {
                        false
                    } else {
                        list.push(bvid.clone());
                        true
                    }
                }
                Err(_) => bail!("AI 陪看分析状态不可用"),
            };
            if acquired {
                break SidebarAnalyzeGuard {
                    engine: self,
                    bvid: bvid.clone(),
                };
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        };
        // Re-check under the start lock: another caller may have created or
        // resumed the conversation while this call waited.
        if !force {
            if self.sidebar_has_paused_run(&bvid) {
                let bundle = self.sidebar_ensure_resume_bundle(&bvid, &config.model);
                self.sidebar_resume_paused_task(session.clone(), bvid.clone(), config.clone());
                focus_saved_conversation(self);
                return Ok(bundle);
            }
            if let Some(cached) = self.sidebar_cached_bundle(&bvid) {
                let phase = cached
                    .get("phase")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("ready");
                if phase == "ready" {
                    let model = cached
                        .get("model")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&config.model);
                    if let Err(error) =
                        self.record_sidebar_overview(&cached, model, None, None, 0)
                    {
                        crate::debug_log(&format!(
                            "sidebar overview persist failed: {error:#}"
                        ));
                    }
                    focus_saved_conversation(self);
                    return Ok(cached);
                }
                if self.sidebar_loop_active(&bvid)
                    || (phase == "paused" && self.sidebar_has_paused_run(&bvid))
                {
                    focus_saved_conversation(self);
                    return Ok(cached);
                }
                if (phase == "enriching" || phase == "paused")
                    && self
                        .sidebar_bundle_get(&bvid)
                        .map(|bundle| !sidebar_overview_text(&bundle).trim().is_empty())
                        .unwrap_or(false)
                {
                    if let Some(generation) = self.sidebar_claim_resumed_enrichment(&bvid) {
                        if let Some(engine) = self.sidebar_self_arc() {
                            engine.sidebar_start_enrich_task(
                                Some(session.clone()),
                                bvid.clone(),
                                None,
                                generation,
                                config.clone(),
                                None,
                                None,
                            );
                        }
                        focus_saved_conversation(self);
                    }
                    return Ok(cached);
                }
            }
        }
        let previous_revision = self
            .sidebar_bundle_get(&bvid)
            .and_then(|bundle| bundle.get("revision").and_then(serde_json::Value::as_u64))
            .unwrap_or(0);
        if force {
            self.sidebar_forget_bundle(&bvid);
        }
        let generation = self.sidebar_next_generation(&bvid);
        self.sidebar_delete_paused_run(&bvid);
        self.sidebar_claim_enrichment(&bvid, generation);
        let (bundle, saved) =
            self.sidebar_begin_conversation(&bvid, &config.model, previous_revision)?;
        self.sidebar_bundle_put(&bvid, &bundle);
        self.sidebar_install_live_chat(&saved);
        self.notify_history(&saved.id);
        if let Some(engine) = self.sidebar_self_arc() {
            engine.sidebar_start_generation_task(
                Some(session),
                bvid.clone(),
                generation,
                config,
                None,
            );
        } else {
            self.sidebar_release_enrichment(&bvid, generation);
            let _ = self.sidebar_fail_bundle(
                &bvid,
                generation,
                "引擎未初始化，无法启动 AI 陪看对话；请重启后重试。",
            );
            bail!("引擎未初始化");
        }
        drop(_guard);
        Ok(bundle)
    }

    /// Answer one AI-sidebar question with the current video's context and
    /// short evidence (subtitle window / full subtitles / taste memory).
    pub async fn sidebar_ask(
        &self,
        session: Arc<Session>,
        bvid: &str,
        question: &str,
        scope: &str,
        position_s: f64,
    ) -> Result<serde_json::Value> {
        self.sidebar_ask_with_image(
            session,
            bvid,
            question,
            scope,
            position_s,
            None,
            "",
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn sidebar_ask_with_image(
        &self,
        session: Arc<Session>,
        bvid: &str,
        question: &str,
        scope: &str,
        position_s: f64,
        image_data_url: Option<&str>,
        image_label: &str,
    ) -> Result<serde_json::Value> {
        let question = question.trim();
        if question.is_empty() {
            bail!("请输入问题");
        }
        let config = self.config()?;
        if config.key.trim().is_empty() {
            bail!("还没有配置模型服务，请在 设置 → 模型接入 里配置");
        }
        let bvid = bvid.trim();
        let opened = self.sidebar_opened_or_open(&session, bvid).await?;
        let scope = match scope.trim() {
            "video" | "full" => "video",
            "taste" | "preference" => "taste",
            _ => "segment",
        };
        let position = if position_s.is_finite() {
            position_s.clamp(0.0, opened.duration_s as f64)
        } else {
            0.0
        };
        let bundle = self.sidebar_cached_bundle(&opened.bvid);
        if let Some(existing) = bundle.as_ref() {
            if let Err(error) =
                self.record_sidebar_overview(existing, &config.model, None, None, 0)
            {
                crate::debug_log(&format!("sidebar overview persist failed: {error:#}"));
            }
        }
        let attachment: Option<(String, AgentImageView)> = match image_data_url
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(raw) => {
                let (bytes, ext) = decode_sidebar_image_data_url(raw)
                    .ok_or_else(|| anyhow!("圈选画面数据无效"))?;
                if bytes.is_empty() {
                    bail!("圈选画面为空");
                }
                let label = {
                    let trimmed = image_label.trim();
                    if trimmed.is_empty() {
                        format!("圈选画面 · {}", mmss(position.max(0.0) as u64))
                    } else {
                        clip(trimmed, 80)
                    }
                };
                let dir = self.sidebar_chat_work_dir(&opened.bvid).join("frames");
                std::fs::create_dir_all(&dir).context("创建圈选画面目录失败")?;
                let path = dir.join(format!("frame-{}.{ext}", now_ms()));
                std::fs::write(&path, &bytes).context("保存圈选画面失败")?;
                let canonical_url = if raw.starts_with("data:") {
                    raw.to_string()
                } else {
                    format!(
                        "data:image/png;base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(&bytes)
                    )
                };
                let view = self.register_agent_image(
                    path,
                    &label,
                    0,
                    0,
                    bytes.len() as u64,
                );
                Some((canonical_url, view))
            }
            None => None,
        };
        let taste = self.taste_get().unwrap_or_else(|_| serde_json::json!({}));
        let mut user =
            sidebar_ask_input(&opened, bundle.as_ref(), &taste, scope, position, question);
        if let Some((_, view)) = attachment.as_ref() {
            user.push_str(&format!(
                "\n\n## 圈选画面（图片输入）\n用户随这条提问附上了一张从当前视频截取的圈选画面（{}），图片上已保留用户画出的圈选笔迹，并已作为图片附在本消息中。请先看这张图片再回答或处理，不要忽略图片，也不要声称看不到图片。\n",
                view.label
            ));
        }
        let started = Instant::now();
        let asked = if let Some((url, _)) = attachment.as_ref() {
            self.ask_with_image(
                &config,
                &config.model,
                SIDEBAR_ASK_SYSTEM,
                &user,
                url,
                1_400,
            )
            .await?
        } else {
            self.ask(&config, &config.model, SIDEBAR_ASK_SYSTEM, &user, 1_400)
                .await?
        };
        let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let (answer, sources) = sidebar_parse_answer(&asked.content, scope, bundle.is_some());
        let attachment_meta = attachment
            .as_ref()
            .map(|(_, view)| (view.key.clone(), view.label.clone(), view.bytes));
        if let Err(error) = self.record_sidebar_turn(
            &opened,
            &config.model,
            question,
            &answer,
            &sources,
            &asked,
            elapsed_ms,
            attachment_meta.as_ref(),
        ) {
            crate::debug_log(&format!("sidebar chat persist failed: {error:#}"));
        }
        let mut payload = serde_json::json!({
            "bvid": opened.bvid,
            "scope": scope,
            "answer": answer,
            "sources": sources,
            "model": config.model,
        });
        if let Some((_, view)) = attachment.as_ref() {
            payload["image"] = serde_json::json!({
                "key": view.key,
                "label": view.label,
            });
        }
        Ok(payload)
    }

    /// Q&A transcript for the AI sidebar 提问 tab, restored from the video's
    /// saved sidebar conversation. Image keys are loaded into the live image
    /// map so `fish.agent.image` can resolve their thumbnails.
    pub fn sidebar_qa_history(&self, bvid: &str) -> Vec<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            return Vec::new();
        }
        let entry_id = sidebar_entry_id(bvid);
        let Ok(Some(saved)) = self.sidebar_load_saved_entry(&entry_id) else {
            return Vec::new();
        };
        if !saved.images.is_empty() {
            if let Ok(mut map) = self.agent_images.lock() {
                for (key, path) in &saved.images {
                    map.entry(key.clone())
                        .or_insert_with(|| PathBuf::from(path));
                }
            }
        }
        sidebar_qa_items_from_steps(&saved.agent.steps)
    }

    /// Save or refresh the auto-generated overview in the video's
    /// `生成-<视频名>` history conversation. Returns whether the stored entry
    /// changed; cached reads with an unchanged overview do not rewrite it.
    fn record_sidebar_overview(
        &self,
        bundle: &serde_json::Value,
        fallback_model: &str,
        fresh_steps: Option<Vec<AgentStepView>>,
        asked: Option<&Asked>,
        elapsed_ms: u64,
    ) -> Result<bool> {
        let bvid = bundle
            .get("bvid")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if bvid.is_empty() {
            return Ok(false);
        }
        let entry_id = sidebar_entry_id(&bvid);
        let _guard = self
            .sidebar_history_lock
            .lock()
            .map_err(|_| anyhow!("侧栏历史状态不可用"))?;
        let existing = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![entry_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
        };
        let previous = existing.and_then(|data| serde_json::from_str::<SavedChat>(&data).ok());
        let Some(mut saved) = apply_sidebar_overview(
            previous,
            bundle,
            fallback_model,
            fresh_steps,
            asked,
            elapsed_ms,
            now_ms(),
        ) else {
            return Ok(false);
        };
        self.sidebar_capture_images(&mut saved);
        self.persist_sidebar_chat(&saved)?;
        self.sidebar_sync_live(&saved);
        let changed_id = saved.id.clone();
        drop(_guard);
        self.notify_history(&changed_id);
        Ok(true)
    }

    /// Save one sidebar Q&A turn into the video's `生成-<视频名>` history
    /// conversation. If that history entry is currently loaded in the main
    /// Agent chat slot, refresh the live slot too so switching away later
    /// cannot persist a stale copy over this turn.
    #[allow(clippy::too_many_arguments)]
    fn record_sidebar_turn(
        &self,
        opened: &OpenedVideo,
        model: &str,
        question: &str,
        answer: &str,
        sources: &[String],
        asked: &Asked,
        elapsed_ms: u64,
        image: Option<&(String, String, u64)>,
    ) -> Result<()> {
        let entry_id = sidebar_entry_id(&opened.bvid);
        let _guard = self
            .sidebar_history_lock
            .lock()
            .map_err(|_| anyhow!("侧栏历史状态不可用"))?;
        let existing = {
            let db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
            db.query_row(
                "SELECT data FROM chats WHERE id = ?1",
                params![entry_id],
                |row| row.get::<_, String>(0),
            )
            .optional()?
        };
        let previous = existing.and_then(|data| serde_json::from_str::<SavedChat>(&data).ok());
        let mut saved = append_sidebar_turn(
            previous,
            opened,
            model,
            question,
            answer,
            sources,
            asked,
            elapsed_ms,
            now_ms(),
        );
        if let Some((key, label, bytes)) = image {
            if let Some(step) = saved
                .agent
                .steps
                .iter_mut()
                .rev()
                .find(|step| sidebar_is_qa_user_step(step))
            {
                step.images.push(AgentImageView {
                    key: key.clone(),
                    label: label.clone(),
                    width: 0,
                    height: 0,
                    bytes: *bytes,
                });
            }
        }
        self.sidebar_capture_images(&mut saved);
        self.persist_sidebar_chat(&saved)?;
        self.sidebar_sync_live(&saved);
        let changed_id = saved.id.clone();
        drop(_guard);
        self.notify_history(&changed_id);
        Ok(())
    }

    fn persist_sidebar_chat(&self, saved: &SavedChat) -> Result<()> {
        let data = serde_json::to_string(saved)?;
        let mut db = self.db.lock().map_err(|_| anyhow!("对话数据库不可用"))?;
        db.execute(
            "INSERT INTO chats (id, title, created_at, updated_at, message_count, \
             tokens_in, tokens_out, tokens_cached, cost_cny, model_ms, data) \
             VALUES (?1, ?2, ?3, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, \
             updated_at = excluded.updated_at, message_count = excluded.message_count, \
             tokens_in = excluded.tokens_in, tokens_out = excluded.tokens_out, \
             tokens_cached = excluded.tokens_cached, cost_cny = excluded.cost_cny, \
             model_ms = excluded.model_ms, data = excluded.data",
            params![
                saved.id,
                saved.title,
                now(),
                saved.messages.len() as i64,
                saved.tokens_in as i64,
                saved.tokens_out as i64,
                saved.tokens_cached as i64,
                saved.cost_cny,
                saved.model_ms as i64,
                data
            ],
        )?;
        sync_chat_messages_db(&mut db, &saved.id, &saved.agent, now())?;
        Ok(())
    }

    /// Start a poster for the current video from the cached sidebar bundle.
    /// Text and jump points are reused; FFmpeg builds the clip/still in the
    /// existing background poster thread.
    pub async fn sidebar_make_poster(
        self: &Arc<Self>,
        session: Arc<Session>,
        bvid: &str,
    ) -> Result<serde_json::Value> {
        let config = self.config()?;
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少视频 bvid");
        }
        let opened = self.sidebar_opened_or_open(&session, bvid).await?;
        let bundle = match self.sidebar_cached_bundle(&opened.bvid) {
            Some(bundle) => bundle,
            None => self.sidebar_analyze(session.clone(), &opened.bvid, false).await?,
        };
        let mut draft = sidebar_poster_draft(&opened, &bundle);
        Self::ensure_poster_visuals(&mut draft, Some(&opened), opened.duration_s);
        let title = draft.title.clone();
        poster::start(session, config.watch.ffmpeg.clone(), draft)?;
        Ok(serde_json::json!({
            "started": true,
            "bvid": opened.bvid,
            "title": title,
        }))
    }

    /// Quick end-of-video rating from the right strip. Updates the local taste
    /// tags and note immediately; no model call.
    pub fn sidebar_rate(
        &self,
        bvid: &str,
        verdict: &str,
        tags: &[String],
    ) -> Result<serde_json::Value> {
        let bvid = bvid.trim();
        if bvid.is_empty() {
            bail!("缺少视频 bvid");
        }
        let verdict = match verdict.trim() {
            "like" => "like",
            "dislike" => "dislike",
            "meh" => "meh",
            _ => bail!("未知评价"),
        };
        let clean: Vec<String> = tags
            .iter()
            .map(|tag| clip(tag.trim().trim_start_matches('#').trim(), 16))
            .filter(|tag| !tag.is_empty())
            .take(8)
            .collect();
        match verdict {
            "like" => self.learn_tags_taste(&clean, true)?,
            "dislike" => self.learn_tags_taste(&clean, false)?,
            _ => {}
        }
        let mut taste = self.taste_get()?;
        let existing = taste
            .get("notes")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string();
        let marker = format!("[右栏评价:{bvid}]");
        let mut lines: Vec<String> = existing
            .lines()
            .filter(|line| !line.trim_start().starts_with(&marker))
            .map(str::to_string)
            .collect();
        let label = match verdict {
            "like" => "好看",
            "dislike" => "不想看",
            _ => "一般",
        };
        let line = if clean.is_empty() {
            format!("{marker} {label}")
        } else {
            format!("{marker} {label}（{}）", clean.join("、"))
        };
        lines.push(line);
        if lines.len() > 24 {
            lines.drain(0..lines.len() - 24);
        }
        let mut notes = lines.join("\n");
        if notes.chars().count() > 1_800 {
            notes = notes
                .chars()
                .rev()
                .take(1_800)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        }
        taste["notes"] = serde_json::Value::String(notes);
        self.taste_set(taste.clone())?;
        Ok(serde_json::json!({ "verdict": verdict, "taste": taste }))
    }
}

/// Parse the taste analyzer answer into the stored tentative profile. The
/// sample counts come from the database, not the model: confidence is clamped
/// to low/medium by sample size and an explicit sample note is always added.
/// Build the fixed user input for `analyze_taste`: every retained home-stream
/// batch and every item's info, with `[已打开·已观看]` / `[已打开·未观看]` /
/// `[未打开]` markers, followed by a dedicated summary of every opened video.
/// Returns `(input, videos_analyzed, opened_analyzed)`.
fn rec_taste_input(groups: &[serde_json::Value]) -> (String, usize, usize) {
    let mut total_videos = 0usize;
    let mut total_opened = 0usize;
    let mut total_watched = 0usize;
    for group in groups {
        let items = group
            .get("items")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for item in items {
            total_videos += 1;
            if item
                .get("opened")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                total_opened += 1;
                if item
                    .get("watched_ms")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
                    > 0
                {
                    total_watched += 1;
                }
            }
        }
    }
    let mut user = format!(
        "以下是用户最近在首页视频流加载过的全部 {} 批视频（最新在前），\
以及每批里哪些视频被打开、观看了多久。\n\
样本：最近 {} 批，共 {} 个视频，打开 {} 个（其中有观看记录 {} 个）。\n\
watched_ms 是视频看到的位置（毫秒），progress 是观看进度 0–1。\n\
每批列出全部视频并在行首标记打开状态；所有批次之后附「已打开的视频汇总」，\
确保所有打开过的视频都被列出。\n\n",
        groups.len(),
        groups.len(),
        total_videos,
        total_opened,
        total_watched
    );
    let mut opened_lines: Vec<String> = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let items = group
            .get("items")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let created = group
            .get("created_at")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let label = group
            .get("label")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .unwrap_or("推荐");
        user.push_str(&format!(
            "## 第 {} 批（{}，时间戳 {}）\n",
            index + 1,
            label,
            created
        ));
        for item in items {
            let bvid = item
                .get("bvid")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let title = item
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let up = item
                .get("up_name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let duration = item
                .get("duration_s")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let tags = string_items(item.get("tags"), 6, 20).join("/");
            let opened = item
                .get("opened")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let watched_ms = item
                .get("watched_ms")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let progress = item
                .get("progress")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let percent = (progress.clamp(0.0, 1.0) * 100.0).round() as i64;
            let tags_part = if tags.is_empty() {
                String::new()
            } else {
                format!(" 标签:{}", tags)
            };
            let (marker, detail) = if opened && watched_ms > 0 {
                (
                    "已打开·已观看",
                    format!(
                        " · 观看 {}（约 {}%，watched_ms={}）",
                        mmss(watched_ms / 1000),
                        percent,
                        watched_ms
                    ),
                )
            } else if opened {
                ("已打开·未观看", " · 观看时长为 0".to_string())
            } else {
                ("未打开", String::new())
            };
            user.push_str(&format!(
                "- [{}] 《{}》（{}） UP:{} 时长:{}{}{}\n",
                marker,
                clip(title, 80),
                bvid,
                clip(up, 30),
                mmss(duration),
                tags_part,
                detail
            ));
            if opened {
                opened_lines.push(format!(
                    "- 第 {} 批（{}）《{}》（{}） · {}{}",
                    index + 1,
                    label,
                    clip(title, 80),
                    bvid,
                    if watched_ms > 0 {
                        format!(
                            "已观看 {}（约 {}%，watched_ms={}）",
                            mmss(watched_ms / 1000),
                            percent,
                            watched_ms
                        )
                    } else {
                        "已打开，观看时长为 0".to_string()
                    },
                    tags_part
                ));
            }
        }
        user.push('\n');
    }
    user.push_str(&format!(
        "## 已打开的视频汇总（共 {} 个，全部列出）\n",
        total_opened
    ));
    if opened_lines.is_empty() {
        user.push_str("（没有打开过的视频）\n");
    } else {
        for line in opened_lines {
            user.push_str(&line);
            user.push('\n');
        }
    }
    (user, total_videos, total_opened)
}

fn parse_rec_taste(
    raw: &str,
    groups_analyzed: usize,
    videos_analyzed: usize,
    opened_analyzed: usize,
    model: &str,
) -> serde_json::Value {
    let parsed = extract_json_object(raw)
        .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok());
    let summary = parsed
        .as_ref()
        .and_then(|value| value.get("summary"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(|text| clip(text, 240))
        .unwrap_or_else(|| clip(raw.trim(), 240));
    let observations = string_items(
        parsed.as_ref().and_then(|value| value.get("observations")),
        6,
        160,
    );
    let likes = {
        let primary = string_items(
            parsed
                .as_ref()
                .and_then(|value| value.get("tentative_likes")),
            6,
            80,
        );
        if primary.is_empty() {
            string_items(
                parsed.as_ref().and_then(|value| value.get("likes")),
                6,
                80,
            )
        } else {
            primary
        }
    };
    let avoids = {
        let primary = string_items(
            parsed
                .as_ref()
                .and_then(|value| value.get("tentative_avoids")),
            6,
            80,
        );
        if primary.is_empty() {
            string_items(
                parsed.as_ref().and_then(|value| value.get("dislikes")),
                6,
                80,
            )
        } else {
            primary
        }
    };
    let next_test = string_items(
        parsed.as_ref().and_then(|value| value.get("next_test")),
        4,
        120,
    );
    let model_confidence = parsed
        .as_ref()
        .and_then(|value| value.get("confidence"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or("low");
    let low_sample = groups_analyzed < 5 || opened_analyzed < 3;
    let confidence = if low_sample || model_confidence == "low" {
        "low"
    } else {
        "medium"
    };
    let sample_note = if low_sample {
        format!(
            "仅基于最近 {} 批、点开 {} 个视频，样本较少，暂时无法判断稳定偏好，只能作为试探方向。",
            groups_analyzed, opened_analyzed
        )
    } else {
        format!(
            "基于最近 {} 批、点开 {} 个视频的点击观察，仍只是初步假设。",
            groups_analyzed, opened_analyzed
        )
    };
    serde_json::json!({
        "summary": summary,
        "observations": observations,
        "tentative_likes": likes,
        "tentative_avoids": avoids,
        "next_test": next_test,
        "confidence": confidence,
        "sample_note": sample_note,
        "groups_analyzed": groups_analyzed,
        "videos_analyzed": videos_analyzed,
        "opened_analyzed": opened_analyzed,
        "updated_at": now(),
        "model": model,
    })
}

// ---------------------------------------------------------------------------
// SQL helpers
// ---------------------------------------------------------------------------

const VERDICT_SELECT: &str = "SELECT v.bvid, COALESCE(w.title, ''), COALESCE(w.up_name, ''), \
     COALESCE(w.cover, ''), v.score, v.verdict, v.one_line, v.reasons_json, v.tags_json, \
     v.quote, v.at, v.tokens_in, v.tokens_out, v.channels, v.coverage, v.coverage_note, \
     v.cost_ms, v.cost_bytes, v.cost_tokens, v.steps_json \
     FROM verdicts v LEFT JOIN videos w ON w.bvid = v.bvid \
     WHERE v.error IS NULL AND v.id = (SELECT v2.id FROM verdicts v2 \
       WHERE v2.bvid = v.bvid AND v2.error IS NULL ORDER BY v2.at DESC, v2.id DESC LIMIT 1) \
     ORDER BY v.at DESC, v.id DESC LIMIT ?1";

fn open_db(path: &Path) -> Result<Connection> {
    let db = Connection::open(path)
        .with_context(|| format!("打开养鱼数据库失败：{}", path.display()))?;
    // WAL keeps a UI read from ever blocking the writer; the file lives beside
    // settings.json, so the extra `-wal` / `-shm` files sit next to it too.
    let mode: String = db
        .query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))
        .unwrap_or_default();
    if mode.to_ascii_lowercase() != "wal" {
        crate::debug_log(&format!("fish.db journal_mode={mode} (WAL unavailable)"));
    }
    db.execute_batch("PRAGMA foreign_keys = ON;")?;
    db.busy_timeout(Duration::from_millis(3_000))?;
    db.execute_batch(SCHEMA).context("创建养鱼数据库表失败")?;
    migrate_verdict_columns(&db).context("迁移 verdicts 证据列失败")?;
    migrate_chat_columns(&db).context("迁移 chats 用量列失败")?;
    backfill_chat_stats(&db).context("回填对话用量失败")?;
    let version: String = db
        .query_row("SELECT v FROM kv WHERE k = 'schema_version'", [], |row| {
            row.get(0)
        })
        .unwrap_or_else(|_| SCHEMA_VERSION.to_string());
    if version != SCHEMA_VERSION {
        // Future migrations hook in here; today only version 1 → 2 exists, and
        // the ALTER TABLE pass above is idempotent, so it already ran.
        crate::debug_log(&format!("fish.db schema_version={version}"));
    }
    Ok(db)
}

/// Add the phase-1 evidence columns to a database created before they existed.
/// `ALTER TABLE ... ADD COLUMN` is the migration: it is idempotent when guarded
/// by `PRAGMA table_info`, and every column has a default so historical rows
/// stay valid without a rewrite.
fn migrate_verdict_columns(db: &Connection) -> Result<()> {
    const COLUMNS: [(&str, &str); 7] = [
        ("channels", "TEXT NOT NULL DEFAULT ''"),
        ("coverage", "REAL NOT NULL DEFAULT 0"),
        ("coverage_note", "TEXT NOT NULL DEFAULT ''"),
        ("cost_ms", "INTEGER NOT NULL DEFAULT 0"),
        ("cost_bytes", "INTEGER NOT NULL DEFAULT 0"),
        ("cost_tokens", "INTEGER NOT NULL DEFAULT 0"),
        ("steps_json", "TEXT NOT NULL DEFAULT '[]'"),
    ];
    let mut statement = db.prepare("PRAGMA table_info(verdicts)")?;
    let existing: Vec<String> = statement
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(statement);
    for (name, definition) in COLUMNS {
        if existing.iter().any(|column| column == name) {
            continue;
        }
        db.execute(
            &format!("ALTER TABLE verdicts ADD COLUMN {name} {definition}"),
            [],
        )
        .with_context(|| format!("ADD COLUMN {name}"))?;
        crate::debug_log(&format!("fish.db migrate verdicts add column={name}"));
    }
    Ok(())
}

/// Add the conversation usage columns to databases created before they
/// existed. Same idempotent pattern as the verdict columns above.
fn migrate_chat_columns(db: &Connection) -> Result<()> {
    const COLUMNS: [(&str, &str); 5] = [
        ("tokens_in", "INTEGER NOT NULL DEFAULT 0"),
        ("tokens_out", "INTEGER NOT NULL DEFAULT 0"),
        ("tokens_cached", "INTEGER NOT NULL DEFAULT 0"),
        ("cost_cny", "REAL NOT NULL DEFAULT 0"),
        ("model_ms", "INTEGER NOT NULL DEFAULT 0"),
    ];
    let mut statement = db.prepare("PRAGMA table_info(chats)")?;
    let existing: Vec<String> = statement
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(statement);
    for (name, definition) in COLUMNS {
        if existing.iter().any(|column| column == name) {
            continue;
        }
        db.execute(
            &format!("ALTER TABLE chats ADD COLUMN {name} {definition}"),
            [],
        )
        .with_context(|| format!("ADD COLUMN chats.{name}"))?;
        crate::debug_log(&format!("fish.db migrate chats add column={name}"));
    }
    Ok(())
}

/// Existing chats were saved before the usage columns existed. Parse their
/// JSON once and fill the columns so the conversation list can show usage
/// without loading every transcript on each refresh.
fn backfill_chat_stats(db: &Connection) -> Result<()> {
    let mut statement = db.prepare(
        "SELECT id, data FROM chats \
         WHERE tokens_in = 0 AND tokens_out = 0 AND cost_cny = 0 AND data <> '{}'",
    )?;
    let rows: Vec<(String, String)> = statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(statement);
    for (id, data) in rows {
        let Ok(saved) = serde_json::from_str::<SavedChat>(&data) else {
            continue;
        };
        let tokens_in = saved.tokens_in.max(saved.agent.tokens_in);
        let tokens_out = saved.tokens_out.max(saved.agent.tokens_out);
        let tokens_cached = saved.tokens_cached.max(saved.agent.tokens_cached);
        let cost = if saved.cost_cny > 0.0 {
            saved.cost_cny
        } else {
            saved.agent.cost_cny
        };
        let model_ms = if saved.model_ms > 0 {
            saved.model_ms
        } else {
            saved.agent.steps.iter().map(|step| step.ms).sum()
        };
        if tokens_in == 0 && tokens_out == 0 && cost == 0.0 {
            continue;
        }
        db.execute(
            "UPDATE chats SET tokens_in = ?2, tokens_out = ?3, tokens_cached = ?4, \
             cost_cny = ?5, model_ms = ?6 WHERE id = ?1",
            params![
                id,
                tokens_in as i64,
                tokens_out as i64,
                tokens_cached as i64,
                cost,
                model_ms as i64
            ],
        )?;
    }
    Ok(())
}

fn upsert_video(tx: &rusqlite::Transaction<'_>, materials: &Materials, at: i64) -> Result<()> {
    tx.execute(
        "INSERT INTO videos (bvid, cid, title, up_mid, up_name, duration_s, view_count, pub_ts, \
         cover, tname, first_seen, last_seen) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?11) \
         ON CONFLICT(bvid) DO UPDATE SET cid = excluded.cid, title = excluded.title, \
         up_mid = excluded.up_mid, up_name = excluded.up_name, \
         duration_s = excluded.duration_s, view_count = excluded.view_count, \
         pub_ts = excluded.pub_ts, cover = excluded.cover, tname = excluded.tname, \
         last_seen = excluded.last_seen",
        params![
            materials.bvid,
            materials.cid as i64,
            materials.title,
            materials.up_mid as i64,
            materials.up_name,
            materials.duration_s as i64,
            materials.view as i64,
            materials.pub_ts,
            materials.cover,
            materials.tname,
            at
        ],
    )?;
    Ok(())
}

fn count(db: &Connection, sql: &str) -> rusqlite::Result<i64> {
    db.query_row(sql, [], |row| row.get(0))
}

/// One window's numbers, plus the two side tables the panels read.
struct Tally {
    counts: FishCounts,
    score_histogram: [u32; 11],
    top_tags: Vec<(String, u32)>,
}

/// Count every video whose **newest** successful verdict is at or after
/// `since`. Re-judging a video replaces its row in the feed, exactly like
/// [`FishEngine::verdicts`], so a re-watch never counts twice in one day.
fn aggregate_since(db: &Connection, since: i64) -> Result<Tally> {
    let mut statement = db.prepare(
        "SELECT score, verdict, tags_json, tokens_in, tokens_out FROM verdicts v \
         WHERE v.error IS NULL AND v.at >= ?1 AND v.id = (SELECT v2.id FROM verdicts v2 \
           WHERE v2.bvid = v.bvid AND v2.error IS NULL \
           ORDER BY v2.at DESC, v2.id DESC LIMIT 1)",
    )?;
    let mut rows = statement.query(params![since])?;
    let mut tally = Tally {
        counts: FishCounts::default(),
        score_histogram: [0; 11],
        top_tags: Vec::new(),
    };
    let mut tags: HashMap<String, u32> = HashMap::new();
    while let Some(row) = rows.next()? {
        let score: f64 = row.get(0)?;
        let verdict: String = row.get(1)?;
        let tags_json: String = row.get(2)?;
        let tokens_in: i64 = row.get(3)?;
        let tokens_out: i64 = row.get(4)?;
        tally.counts.watched += 1;
        match verdict.trim() {
            "看" => tally.counts.recommend += 1,
            "不看" => tally.counts.skip += 1,
            _ => tally.counts.maybe += 1,
        }
        tally.counts.tokens_in += tokens_in.max(0) as u64;
        tally.counts.tokens_out += tokens_out.max(0) as u64;
        tally.score_histogram[score_bucket(score)] += 1;
        for tag in parse_string_list(&tags_json) {
            *tags.entry(tag).or_insert(0) += 1;
        }
    }
    let mut top: Vec<(String, u32)> = tags.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top.truncate(8);
    tally.top_tags = top;
    Ok(tally)
}

fn last_verdict(db: &Connection) -> Result<Option<VerdictView>> {
    let mut statement = db.prepare(VERDICT_SELECT)?;
    let mut rows = statement.query(params![1i64])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    Ok(Some(verdict_from_row(row)?))
}

fn verdict_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<VerdictView> {
    let reasons: String = row.get(7)?;
    let tags: String = row.get(8)?;
    let channels: String = row.get(13)?;
    let coverage: f64 = row.get(14)?;
    let coverage_note: String = row.get(15)?;
    let cost_ms: i64 = row.get(16)?;
    let cost_bytes: i64 = row.get(17)?;
    let cost_tokens: i64 = row.get(18)?;
    let steps_json: String = row.get(19)?;
    Ok(VerdictView {
        bvid: row.get(0)?,
        title: row.get(1)?,
        up_name: row.get(2)?,
        cover: row.get(3)?,
        score: row.get(4)?,
        verdict: row.get(5)?,
        one_line: row.get(6)?,
        reasons: parse_string_list(&reasons),
        tags: parse_string_list(&tags),
        quote: row.get(9)?,
        at: row.get(10)?,
        tokens_in: row.get::<_, i64>(11)?.max(0) as u64,
        tokens_out: row.get::<_, i64>(12)?.max(0) as u64,
        evidence: Evidence::from_columns(
            &channels,
            coverage,
            &coverage_note,
            cost_ms.max(0) as u64,
            cost_bytes.max(0) as u64,
            cost_tokens.max(0) as u64,
            &steps_json,
        ),
    })
}

fn parse_string_list(json: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(json).unwrap_or_default()
}

fn json_or_empty<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "[]".to_string())
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

/// The feed row as the watch plan's starting metadata.
fn meta_of(materials: &Materials) -> Meta {
    Meta {
        bvid: materials.bvid.clone(),
        cid: materials.cid,
        aid: materials.aid,
        title: materials.title.clone(),
        up_mid: materials.up_mid,
        up_name: materials.up_name.clone(),
        duration_s: materials.duration_s,
        view: materials.view,
        pub_ts: materials.pub_ts,
        cover: materials.cover.clone(),
        tname: materials.tname.clone(),
        desc: materials.desc.clone(),
    }
}

/// Fold the watch result back into the row shape `build_prompt` and the
/// `signals` table already use. The `videos` columns keep the feed's values;
/// only what the steps learned replaces them.
fn materials_from_gathered(
    base: &Materials,
    gathered: &Gathered,
    evidence: &Evidence,
) -> Materials {
    let mut materials = base.clone();
    materials.bvid = gathered.meta.bvid.clone();
    materials.cid = gathered.meta.cid;
    materials.aid = gathered.meta.aid;
    materials.title = gathered.meta.title.clone();
    materials.up_mid = gathered.meta.up_mid;
    materials.up_name = gathered.meta.up_name.clone();
    materials.duration_s = gathered.meta.duration_s;
    materials.view = gathered.meta.view;
    materials.pub_ts = gathered.meta.pub_ts;
    materials.cover = gathered.meta.cover.clone();
    materials.tname = gathered.meta.tname.clone();
    materials.desc = gathered.meta.desc.clone();
    materials.summary = gathered.summary.clone();
    materials.outline = gathered.outline.clone();
    materials.transcript = gathered.transcript.clone();
    materials.transcript_source = if gathered.transcript.trim().is_empty() {
        "none".to_string()
    } else if gathered.transcript_source.trim().is_empty() {
        "official".to_string()
    } else {
        gathered.transcript_source.clone()
    };
    materials.comments = gathered
        .comments
        .iter()
        .map(|comment| StoredComment {
            like: comment.like,
            text: comment.text.clone(),
        })
        .collect();
    materials.danmaku = gathered
        .danmaku
        .iter()
        .map(|peak| Peak {
            minute: peak.minute,
            count: peak.count,
            sample: peak.sample.clone(),
        })
        .collect();
    materials.frame_observations = gathered
        .frames
        .as_ref()
        .map(|frames| frames.observations.clone())
        .unwrap_or_default();
    materials.coverage_note = evidence.coverage_note.clone();
    materials
}

/// True while any player window is playing or buffering. Updated on the UI
/// thread by a small timer in `main.rs` (the player state is `Rc<RefCell<…>>`,
/// not shareable), and polled by the frames step, which waits instead of competing
/// for the GPU with playback.
static PLAYBACK_BUSY: AtomicBool = AtomicBool::new(false);

/// Publish the current playback state to the fish engine. Called from the UI
/// thread only.
pub fn note_playback_busy(busy: bool) {
    PLAYBACK_BUSY.store(busy, Ordering::Relaxed);
}

fn playback_gate() -> Option<Arc<dyn Fn() -> bool + Send + Sync>> {
    Some(Arc::new(|| PLAYBACK_BUSY.load(Ordering::Relaxed)))
}

/// Bucket danmaku by minute and keep the busiest ones (with a sample line).
/// The exact first `(system, user)` pair of a continuous agent run.
fn agent_initial_prompt(config: &EngineConfig) -> (String, String) {
    let instruction = settings::normalise_fish_instruction(&config.instruction);
    let mut system = agent_tools::SYSTEM_PROMPT.to_string();
    system.push_str("\n\n## 鱼主人的指令\n");
    system.push_str(&instruction);
    let user =
        "开始一轮看片。候选来源是「首页视频流」。\n\
         先获取候选，按标题挑一个，再打开视频读视频信息和评论。\n\
         觉得值得看就分段看，觉得没意思就随时给出评分结束。"
            .to_string();
    (system, user)
}

fn agent_request(
    config: &EngineConfig,
    messages: &[serde_json::Value],
    tools: &serde_json::Value,
    stream: bool,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": config.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.4,
        "max_tokens": 384_000,
        "stream": stream,
    });
    if stream {
        body["stream_options"] = serde_json::json!({ "include_usage": true });
    }
    body
}

/// Parsed answer for a non-streamed (JSON) model response.
fn parse_ask_response(text: &str) -> Result<AgentAsk> {
    let parsed: ChatResp =
        serde_json::from_str(text).map_err(|err| anyhow!("模型 API 响应解析失败：{err}"))?;
    let usage = parsed.usage.unwrap_or_default();
    let tokens_cached = usage.cached_tokens();
    let cost_cny = deepseek_cost_cny(
        tokens_cached,
        usage.prompt_tokens.saturating_sub(tokens_cached),
        usage.completion_tokens,
        deepseek_is_peak(SystemTime::now()),
    );
    let choice = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("模型没有返回 choice"))?;
    let finish_reason = choice.finish_reason;
    let message = choice
        .message
        .ok_or_else(|| anyhow!("模型没有返回 message"))?;
    let reasoning_chars = message.reasoning_content.chars().count();
    let tool_calls = message
        .tool_calls
        .into_iter()
        .filter(|call| is_valid_tool_name(&call.function.name))
        .map(|call| AgentToolCall {
            id: call.id,
            name: call.function.name.trim().to_string(),
            arguments: call.function.arguments,
        })
        .collect::<Vec<_>>();
    let content = message.content.unwrap_or_default();
    if content.trim().is_empty() && tool_calls.is_empty() {
        crate::debug_log(&format!(
            "model empty response finish_reason={finish_reason} reasoning_chars={reasoning_chars}"
        ));
        return Err(anyhow!(
            "模型返回了空内容（finish_reason={finish_reason}，reasoning {reasoning_chars} 字符）。可能是输出上限用尽，请重试或把任务拆小。"
        ));
    }
    let response = serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|value| serde_json::to_string_pretty(&value).ok())
        .unwrap_or_else(|| clip(text, 24_000));
    Ok(AgentAsk {
        content,
        reasoning: message.reasoning_content,
        tool_calls,
        tokens_in: usage.prompt_tokens,
        tokens_out: usage.completion_tokens,
        tokens_cached,
        cost_cny,
        response,
    })
}

/// Folds OpenAI-compatible `chat.completion.chunk` events into one AgentAsk.
#[derive(Default)]
struct AgentStreamAccum {
    id: String,
    model: String,
    content: String,
    reasoning: String,
    /// Keyed by the streamed tool-call index, so one model turn can issue any
    /// number of calls (no fixed index cap) and still restore call order.
    tool_calls: BTreeMap<usize, AgentToolCall>,
    finish_reason: String,
    usage: Option<ChatUsage>,
    done: bool,
}

impl AgentStreamAccum {
    /// Apply one SSE JSON payload and return the reasoning / content deltas
    /// that arrived in this chunk so the UI can stream them.
    fn feed(&mut self, chunk: ChatStreamChunk) -> Result<(String, String)> {
        if let Some(error) = chunk.error.as_ref() {
            let message = error
                .get("message")
                .and_then(|value| value.as_str())
                .map(|value| value.to_string())
                .unwrap_or_else(|| error.to_string());
            bail!("模型流式响应出错：{message}");
        }
        if !chunk.id.is_empty() {
            self.id = chunk.id;
        }
        if !chunk.model.is_empty() {
            self.model = chunk.model;
        }
        if let Some(usage) = chunk.usage {
            self.usage = Some(usage);
        }
        let mut reasoning_delta = String::new();
        let mut content_delta = String::new();
        for choice in chunk.choices {
            if !choice.finish_reason.is_empty() {
                self.finish_reason = choice.finish_reason;
            }
            let delta = choice.delta;
            let reasoning = if !delta.reasoning_content.is_empty() {
                delta.reasoning_content
            } else {
                delta.reasoning
            };
            if !reasoning.is_empty() {
                self.reasoning.push_str(&reasoning);
                reasoning_delta.push_str(&reasoning);
            }
            if !delta.content.is_empty() {
                self.content.push_str(&delta.content);
                content_delta.push_str(&delta.content);
            }
            for call in delta.tool_calls {
                let index = call.index;
                let slot = self.tool_calls.entry(index).or_default();
                if !call.id.is_empty() {
                    slot.id = call.id;
                }
                let streamed_name = call.function.name.trim();
                if is_valid_tool_name(streamed_name) {
                    slot.name = streamed_name.to_string();
                }
                if !call.function.arguments.is_empty() {
                    slot.arguments.push_str(&call.function.arguments);
                }
            }
        }
        Ok((reasoning_delta, content_delta))
    }

    fn into_ask(self, config: &EngineConfig) -> Result<AgentAsk> {
        let AgentStreamAccum {
            id,
            model,
            content,
            reasoning,
            tool_calls,
            finish_reason,
            usage,
            done: _,
        } = self;
        let tool_calls: Vec<AgentToolCall> = tool_calls
            .into_values()
            .filter(|call| is_valid_tool_name(&call.name))
            .collect();
        let reasoning_chars = reasoning.chars().count();
        if content.trim().is_empty() && tool_calls.is_empty() {
            crate::debug_log(&format!(
                "model empty stream response finish_reason={finish_reason} reasoning_chars={reasoning_chars}"
            ));
            return Err(anyhow!(
                "模型返回了空内容（finish_reason={finish_reason}，reasoning {reasoning_chars} 字符）。可能是输出上限用尽，请重试或把任务拆小。"
            ));
        }
        let usage = usage.unwrap_or_default();
        let tokens_cached = usage.cached_tokens();
        let cost_cny = deepseek_cost_cny(
            tokens_cached,
            usage.prompt_tokens.saturating_sub(tokens_cached),
            usage.completion_tokens,
            deepseek_is_peak(SystemTime::now()),
        );
        let response_value = serde_json::json!({
            "id": &id,
            "object": "chat.completion",
            "model": if model.is_empty() { config.model.clone() } else { model },
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": &content,
                    "reasoning_content": &reasoning,
                    "tool_calls": tool_calls.iter().map(|call| serde_json::json!({
                        "id": call.id,
                        "type": "function",
                        "function": { "name": call.name, "arguments": call.arguments }
                    })).collect::<Vec<_>>(),
                },
                "finish_reason": &finish_reason,
            }],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.prompt_tokens.saturating_add(usage.completion_tokens),
                "prompt_cache_hit_tokens": usage.prompt_cache_hit_tokens,
                "prompt_tokens_details": { "cached_tokens": usage.prompt_tokens_details.cached_tokens },
                "opencode": { "tokens": { "cache_read": usage.opencode.tokens.cache_read } },
            },
        });
        let response =
            serde_json::to_string_pretty(&response_value).unwrap_or_else(|_| "{}".to_string());
        Ok(AgentAsk {
            content,
            reasoning,
            tool_calls,
            tokens_in: usage.prompt_tokens,
            tokens_out: usage.completion_tokens,
            tokens_cached,
            cost_cny,
            response,
        })
    }
}

/// Consume one SSE line. Returns true on `[DONE]`.
fn apply_sse_line(
    line: &str,
    acc: &mut AgentStreamAccum,
    stream: &mut Option<&mut AskStream<'_>>,
) -> Result<bool> {
    let Some(data) = line.trim_start().strip_prefix("data:") else {
        return Ok(false);
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(false);
    }
    if data == "[DONE]" {
        return Ok(true);
    }
    let chunk: ChatStreamChunk =
        serde_json::from_str(data).map_err(|err| anyhow!("模型流式响应解析失败：{err}"))?;
    let (reasoning_delta, content_delta) = acc.feed(chunk)?;
    if let Some(sink) = stream.as_deref_mut() {
        if !reasoning_delta.is_empty() || !content_delta.is_empty() {
            (sink.on_delta)(&reasoning_delta, &content_delta);
        }
    }
    Ok(false)
}

async fn read_stream_ask(
    config: &EngineConfig,
    response: reqwest::Response,
    stream: Option<&mut AskStream<'_>>,
) -> Result<AgentAsk> {
    use futures::StreamExt;
    let mut acc = AgentStreamAccum::default();
    let mut stream = stream;
    let mut buffer: Vec<u8> = Vec::new();
    let mut body = response.bytes_stream();
    'outer: while let Some(chunk) = body.next().await {
        let chunk = chunk.context("读取模型流式响应失败")?;
        buffer.extend_from_slice(&chunk);
        while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=position).collect();
            let line = String::from_utf8_lossy(&raw[..raw.len().saturating_sub(1)]);
            let line = line.trim_end_matches('\r');
            if apply_sse_line(line, &mut acc, &mut stream)? {
                acc.done = true;
                break 'outer;
            }
        }
    }
    if !acc.done && !buffer.is_empty() {
        let line = String::from_utf8_lossy(&buffer);
        let _ = apply_sse_line(line.trim_end_matches('\r'), &mut acc, &mut stream)?;
    }
    acc.into_ask(config)
}

fn parse_stream_text_ask(
    config: &EngineConfig,
    text: &str,
    mut stream: Option<&mut AskStream<'_>>,
) -> Result<AgentAsk> {
    let mut acc = AgentStreamAccum::default();
    for line in text.lines() {
        if apply_sse_line(line, &mut acc, &mut stream)? {
            break;
        }
    }
    acc.into_ask(config)
}

/// The transcript must not store megabytes of base64 contact sheets. Keep the
/// exact message structure and replace each data URL with a size marker.
fn messages_for_display(messages: &[serde_json::Value]) -> Vec<serde_json::Value> {
    let mut copy = messages.to_vec();
    for message in &mut copy {
        redact_image_data(message);
    }
    copy
}

/// Drop image-bearing user messages from the API history after the model has
/// seen them. The UI keeps the actual contact sheets on the tool row.
fn compact_image_messages(messages: &mut [serde_json::Value]) {
    for message in messages.iter_mut() {
        if message.get("role").and_then(|role| role.as_str()) != Some("user") {
            continue;
        }
        let Some(content) = message.get_mut("content") else {
            continue;
        };
        if content.is_array() {
            *content = serde_json::Value::String(
                "[更早的画面拼图已从上下文移除以节省上下文；不要再重复请求同一段画面，请直接基于已看到的内容和工具结果继续分析或写入结果。]"
                    .to_string(),
            );
        }
    }
}

fn redact_image_data(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) if text.starts_with("data:image/") => {
            let prefix = text.split(',').next().unwrap_or("data:image/jpeg;base64");
            *text = format!("{prefix},<omitted {} chars>", text.len());
        }
        serde_json::Value::Array(items) => {
            for item in items {
                redact_image_data(item);
            }
        }
        serde_json::Value::Object(map) => {
            for item in map.values_mut() {
                redact_image_data(item);
            }
        }
        _ => {}
    }
}

fn is_valid_tool_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("null")
}

fn saved_chat_sidebar_bvid(saved: &SavedChat) -> Option<String> {
    if let Some(bvid) = saved
        .sidebar_bundle
        .as_ref()
        .and_then(|bundle| bundle.get("bvid"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|bvid| !bvid.is_empty())
    {
        return Some(bvid.to_string());
    }
    let agent_bvid = saved.agent.bvid.trim();
    if !agent_bvid.is_empty() {
        return Some(agent_bvid.to_string());
    }
    saved
        .id
        .strip_prefix("sidebar-")
        .map(str::trim)
        .filter(|bvid| !bvid.is_empty())
        .map(str::to_string)
}

fn canonical_or_absolute(path: &Path) -> Option<PathBuf> {
    if let Ok(value) = std::fs::canonicalize(path) {
        return Some(value);
    }
    if !path.is_absolute() {
        return None;
    }
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = path;
    while !cursor.exists() {
        suffix.push(cursor.file_name()?.to_os_string());
        cursor = cursor.parent()?;
    }
    let mut base = std::fs::canonicalize(cursor).ok()?;
    for part in suffix.into_iter().rev() {
        base.push(part);
    }
    Some(base)
}

/// Only delete work dirs/images created under the app's own temp roots; a
/// saved row must never be able to point retention at an arbitrary folder.
fn generated_agent_path_allowed(path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    let Some(resolved) = canonical_or_absolute(path) else {
        return false;
    };
    let temp = std::env::temp_dir();
    for name in [
        "biibiagent-fish-chat",
        "biibiagent-fish-agent",
        "biibiagent-fish-active",
    ] {
        let root = temp.join(name);
        let Some(root_resolved) = canonical_or_absolute(&root) else {
            continue;
        };
        if resolved != root_resolved && resolved.starts_with(&root_resolved) {
            return true;
        }
    }
    false
}

fn remove_generated_agent_path(path: &Path) {
    if !generated_agent_path_allowed(path) {
        return;
    }
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if meta.is_dir() {
        let _ = std::fs::remove_dir_all(path);
    } else if meta.is_file() || meta.file_type().is_symlink() {
        let _ = std::fs::remove_file(path);
    }
}

fn prune_old_cache_files(
    dir: &Path,
    cutoff_ms: i64,
    extension: Option<&str>,
    protected_bvids: &HashSet<String>,
    frame_cache: bool,
) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(ext) = extension {
            if !name.ends_with(ext) {
                continue;
            }
        }
        let protected = if frame_cache {
            protected_bvids.iter().any(|bvid| {
                let safe = sidebar_safe_id(bvid);
                !safe.is_empty() && name.starts_with(&format!("v1-{safe}-"))
            })
        } else {
            let stem = name.strip_suffix(".json").unwrap_or(&name);
            let bvid_stem = stem.strip_prefix("pause-").unwrap_or(stem);
            protected_bvids
                .iter()
                .any(|bvid| sidebar_safe_id(bvid) == bvid_stem)
        };
        if protected {
            continue;
        }
        let modified_ms = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|elapsed| elapsed.as_millis().min(i64::MAX as u128) as i64)
            .unwrap_or(0);
        if modified_ms > 0 && modified_ms < cutoff_ms && std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Parse strict JSON, retrying after escaping unescaped inner double quotes and
/// raw control characters. Unlike `parse_tool_arguments` it never closes a
/// truncated object.
fn parse_tool_arguments_lenient(raw: &str) -> Result<serde_json::Value> {
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    if let Ok(value) = serde_json::from_str(raw) {
        return Ok(value);
    }
    let repaired = repair_unescaped_json_quotes(raw);
    serde_json::from_str(&repaired).map_err(|err| anyhow!("工具参数不是 JSON：{err}"))
}

fn parse_tool_arguments(raw: &str) -> Result<serde_json::Value> {
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    if let Ok(value) = parse_tool_arguments_lenient(raw) {
        return Ok(value);
    }
    // DeepSeek can hit the output token ceiling in the middle of a long
    // `quote`/`reasons` string. Close the open string and containers so the
    // fields that did arrive are still usable; a retry is optional.
    let repaired = repair_truncated_json(&repair_unescaped_json_quotes(raw));
    serde_json::from_str(&repaired).map_err(|err| anyhow!("工具参数不是 JSON：{err}"))
}

/// Escape double quotes/newlines that appear inside JSON string values without
/// a backslash (common in Chinese text such as 做"咕"音). Quotes followed by
/// structural punctuation remain closing quotes.
fn repair_unescaped_json_quotes(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            if escaped {
                out.push(ch);
                escaped = false;
                i += 1;
                continue;
            }
            if ch == '\\' {
                out.push(ch);
                escaped = true;
                i += 1;
                continue;
            }
            if ch == '"' {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                let next = chars.get(j).copied();
                if matches!(next, None | Some(',') | Some('}') | Some(']') | Some(':')) {
                    in_string = false;
                    out.push(ch);
                } else {
                    out.push_str("\\\"");
                }
                i += 1;
                continue;
            }
            match ch {
                '\n' => {
                    out.push_str("\\n");
                    i += 1;
                    continue;
                }
                '\r' => {
                    out.push_str("\\r");
                    i += 1;
                    continue;
                }
                '\t' => {
                    out.push_str("\\t");
                    i += 1;
                    continue;
                }
                control if (control as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", control as u32));
                    i += 1;
                    continue;
                }
                other => out.push(other),
            }
            i += 1;
        } else {
            if ch == '"' {
                in_string = true;
            }
            out.push(ch);
            i += 1;
        }
    }
    out
}

/// Best-effort repair for a JSON object cut off by the token limit. It only
/// closes what is open; it never invents field values.
fn repair_truncated_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    let mut in_string = false;
    let mut escaped = false;
    let mut braces: Vec<char> = Vec::new();
    for ch in raw.chars() {
        out.push(ch);
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => braces.push(ch),
            '}' | ']' => {
                braces.pop();
            }
            _ => {}
        }
    }
    if escaped {
        out.push('\\');
        out.push('"');
    } else if in_string {
        out.push('"');
    }
    // Trim a dangling key or comma (`"reasons":` / `...,`) so the closers can
    // still make a valid object.
    let trimmed = out.trim_end();
    if trimmed.ends_with(':') || trimmed.ends_with(',') {
        out = trimmed.trim_end_matches([':', ',']).trim_end().to_string();
    }
    for open in braces.into_iter().rev() {
        out.push(if open == '{' { '}' } else { ']' });
    }
    out
}

fn open_video_json(opened: &OpenedVideo) -> serde_json::Value {
    let comments: Vec<serde_json::Value> = opened
        .comments
        .iter()
        .map(|comment| {
            serde_json::json!({
                "user": comment.user,
                "like": comment.like,
                "replies": comment.replies,
                "time": comment.time,
                "text": comment.text,
            })
        })
        .collect();
    serde_json::json!({
        "bvid": opened.bvid,
        "cid": opened.cid,
        "title": opened.title,
        "up_name": opened.up_name,
        "duration": mmss(opened.duration_s),
        "duration_s": opened.duration_s,
        "view": opened.view,
        "pub_ts": opened.pub_ts,
        "tname": opened.tname,
        "desc": clip(&opened.desc, 1_200),
        "comments_total": opened.comments_total,
        "comment_count": comments.len(),
        "comments": comments,
        "subtitle_source": if opened.cues.is_empty() { "none" } else { "official" },
        "subtitle_cues": opened.cues.len(),
        "cues": opened.cues.iter().take(12).map(|cue| {
            serde_json::json!({
                "at": mmss(cue.start_s.max(0.0) as u64),
                "text": clip(&cue.text, 160),
            })
        }).collect::<Vec<_>>(),
    })
}

/// Detailed video-information card for the conversational Agent. Comments are
/// deliberately absent: the `comments` tool owns that surface.
fn video_info_json(opened: &OpenedVideo) -> serde_json::Value {
    serde_json::json!({
        "bvid": opened.bvid,
        "aid": opened.aid,
        "cid": opened.cid,
        "title": opened.title,
        "description": clip(&opened.desc, 4_000),
        "category": opened.tname,
        "cover": opened.cover,
        "duration": mmss(opened.duration_s),
        "duration_s": opened.duration_s,
        "pub_ts": opened.pub_ts,
        "pub_date": ymd(opened.pub_ts),
        "resolution": { "width": opened.width, "height": opened.height },
        "up": {
            "mid": opened.up_mid,
            "name": opened.up_name,
            "face": opened.owner_face,
        },
        "stats": {
            "view": opened.view,
            "danmaku": opened.stat_danmaku,
            "like": opened.stat_like,
            "coin": opened.stat_coin,
            "favorite": opened.stat_favorite,
            "reply": opened.stat_reply,
            "share": opened.stat_share,
        },
        "pages": &opened.pages,
        "season": &opened.season,
    })
}

/// Merge watched clip intervals so overlapping/nearby ranges do not inflate the
/// coverage number.
fn merged_seconds(clips: &[AgentClipRecord]) -> u64 {
    if clips.is_empty() {
        return 0;
    }
    let mut ranges: Vec<(u64, u64)> = clips
        .iter()
        .filter(|clip| clip.end_s > clip.start_s)
        .map(|clip| (clip.start_s, clip.end_s))
        .collect();
    ranges.sort_by_key(|range| range.0);
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged.iter().map(|(start, end)| end - start).sum()
}

fn pretty_json(value: &serde_json::Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| "{}".to_string())
}

// ---------------------------------------------------------------------------
// Prompt
// ---------------------------------------------------------------------------

/// The exact OpenAI-compatible body sent to DeepSeek. `ask` posts it and the
/// transcript prints the same object as the thinking card's request.
fn deepseek_multimodal_request(
    model: &str,
    system: &str,
    user: &str,
    image_data_url: &str,
    max_tokens: u32,
) -> serde_json::Value {
    let mut messages = Vec::new();
    if !system.trim().is_empty() {
        messages.push(serde_json::json!({ "role": "system", "content": system }));
    }
    messages.push(serde_json::json!({
        "role": "user",
        "content": [
            { "type": "text", "text": user },
            { "type": "image_url", "image_url": { "url": image_data_url, "detail": "high" } }
        ]
    }));
    serde_json::json!({
        "model": model,
        "messages": messages,
        "response_format": { "type": "json_object" },
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": false,
    })
}

fn deepseek_request(model: &str, system: &str, user: &str, max_tokens: u32) -> serde_json::Value {
    let mut messages = Vec::new();
    if !system.trim().is_empty() {
        messages.push(serde_json::json!({ "role": "system", "content": system }));
    }
    messages.push(serde_json::json!({ "role": "user", "content": user }));
    serde_json::json!({
        "model": model,
        "messages": messages,
        "response_format": { "type": "json_object" },
        "temperature": 0.3,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": false,
    })
}

/// Build `(system, user)` for one video. The material sections always appear in
/// the same order and the 鱼主人的指令 is the last one before the output schema.
fn build_prompt(materials: &Materials, instruction: &str) -> (String, String) {
    let instruction = settings::normalise_fish_instruction(instruction);
    let mut out = String::new();
    out.push_str("请替鱼主人判断：这个视频值不值得看。\n\n");

    out.push_str("## 视频元数据\n");
    out.push_str(&format!(
        "标题：{}\n",
        if materials.title.trim().is_empty() {
            ("（无标题）").to_string()
        } else {
            materials.title.trim().to_string()
        }
    ));
    out.push_str(&format!(
        "UP主：{}（mid {}）\n",
        if materials.up_name.trim().is_empty() {
            "未知"
        } else {
            materials.up_name.trim()
        },
        materials.up_mid
    ));
    out.push_str(&format!(
        "时长：{}（{} 秒）\n",
        mmss(materials.duration_s),
        materials.duration_s
    ));
    out.push_str(&format!("播放：{}\n", materials.view));
    out.push_str(&format!("发布：{}\n", ymd(materials.pub_ts)));
    out.push_str(&format!(
        "分区：{}\n",
        if materials.tname.trim().is_empty() {
            "未知"
        } else {
            materials.tname.trim()
        }
    ));
    out.push_str(&format!(
        "简介：{}\n",
        if materials.desc.trim().is_empty() {
            "（没有简介）".to_string()
        } else {
            clip(&collapse_ws(&materials.desc), PROMPT_DESC_CHARS)
        }
    ));

    out.push_str("\n## AI 摘要\n");
    if materials.summary.trim().is_empty() {
        out.push_str("（接口没有给出摘要。）\n");
    } else {
        out.push_str(materials.summary.trim());
        out.push('\n');
    }

    out.push_str("\n## AI 提纲\n");
    if materials.outline.is_empty() {
        out.push_str("（接口没有给出提纲。）\n");
    } else {
        for section in &materials.outline {
            out.push_str(&format!(
                "[{}] {}\n",
                mmss(section.timestamp),
                section.title.trim()
            ));
            for point in &section.points {
                out.push_str(&format!(
                    "  - [{}] {}\n",
                    mmss(point.timestamp),
                    point.content
                ));
            }
        }
    }

    if !materials.transcript.trim().is_empty() {
        out.push_str("\n## AI 字幕\n");
        out.push_str(&clip_transcript(&materials.transcript));
        out.push('\n');
    }

    // The comment thread is always presented, transcript or not: it is what
    // the audience argues about, and the owner asked for it to be part of how
    // the fish "watches". Budgeted so a viral thread cannot crowd out the
    // transcript.
    out.push_str("\n## 热门评论（按点赞）\n");
    if materials.comments.is_empty() {
        out.push_str("（没有拿到评论。）\n");
    } else {
        let mut used = 0usize;
        for comment in &materials.comments {
            if comment.text.trim().is_empty() {
                continue;
            }
            let line = format!(
                "- [赞 {}] {}\n",
                comment.like,
                clip(&collapse_ws(&comment.text), PROMPT_COMMENT_CHARS)
            );
            used = used.saturating_add(line.chars().count());
            if used > PROMPT_COMMENTS_BUDGET {
                out.push_str("…\n");
                break;
            }
            out.push_str(&line);
        }
    }

    out.push_str("\n## 弹幕峰值\n");
    if materials.danmaku.is_empty() {
        out.push_str("（没有拿到弹幕。）\n");
    } else {
        for peak in &materials.danmaku {
            out.push_str(&format!(
                "- {}–{} 共 {} 条：{}\n",
                mmss(peak.minute as u64 * 60),
                mmss(peak.minute as u64 * 60 + 59),
                peak.count,
                peak.sample
            ));
        }
    }

    if !materials.frame_observations.trim().is_empty() {
        out.push_str("\n## 画面观察（抽样画面，不代表完整观看）\n");
        out.push_str(
            "下面只来自每隔一段时间抽一张的画面，不是逐帧观看；没画到的段落不要当作没有内容。\n",
        );
        out.push_str(materials.frame_observations.trim());
        out.push('\n');
    }

    if !materials.coverage_note.trim().is_empty() {
        out.push_str("\n## 取证范围\n");
        out.push_str(&materials.coverage_note);
        out.push('\n');
    }

    if materials.transcript.trim().is_empty() {
        out.push_str(
            "\n（这个视频没有 AI 字幕，上面的评论和弹幕峰值就是能拿到的全部内容材料。）\n",
        );
    }

    out.push_str("\n## 鱼主人的指令\n");
    out.push_str(&instruction);
    out.push('\n');

    out.push_str("\n## 输出\n");
    out.push_str(
        "只输出一个 JSON 对象，不要加解释、不要加代码块：\n\
         {\"score\": 0-10 的数字, \"verdict\": \"看\" 或 \"不看\" 或 \"也许\", \
         \"one_line\": \"一句话结论\", \"reasons\": [\"依据，只能来自材料\"], \
         \"tags\": [\"短标签\"], \"quote\": \"材料里最有代表性的一句原话\"}\n\n\
         评分锚点（必须按这个尺子给，不要都卡在 6 分）：\n\
         - 9-10：必看。信息密度高、有实测/一手经验、看完能直接用到。\n\
         - 7-8：值得看。有明确价值，少量注水。\n\
         - 5-6：看情况。有价值但可以只看片段，请在 one_line 里写出该跳到哪一段。\n\
         - 3-4：不值得。标题或封面与内容不符，或大段是流水账/广告。\n\
         - 0-2：别点开。纯标题党、纯引流、无有效信息。\n\n\
         判断规则：\n\
         1. 先给结论，再找依据。不要用“信息不足”当默认答案。\n\
         2. 标题党、封面党、前 30 秒纯引流 —— 直接判“不看”，并在 reasons 里指出证据。\n\
         3. 同一件事反复讲的，按实际有效信息量给分，不按时长给分。\n\
         4. reasons 写“为什么值/不值”，不要复述剧情；最多 4 条，每条不超过 60 字。\n\
         5. quote 必须是材料里真实出现过的一句原话，不要改写。\n\
         6. 区分证据来源：口播/字幕里说到的、抽样画面里看到的、你自己推断的，不能混为一谈；\
         画面只在有“画面观察”段时才能当作依据，并且必须注明来自抽样画面。\n",
    );
    (SYSTEM_PROMPT.to_string(), out)
}

/// Keep the first [`PROMPT_HEAD_CHARS`] characters and the last
/// [`PROMPT_TAIL_CHARS`], with a `…` marker in between.
fn clip_transcript(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= PROMPT_HEAD_CHARS {
        return text.to_string();
    }
    let head: String = chars[..PROMPT_HEAD_CHARS].iter().collect();
    let tail_from = chars.len().saturating_sub(PROMPT_TAIL_CHARS);
    let tail: String = chars[tail_from..].iter().collect();
    format!("{head}\n…\n{tail}")
}

// ---------------------------------------------------------------------------
// Verdict parsing
// ---------------------------------------------------------------------------

/// Parse the model's answer into a verdict.
///
/// Tolerant by design: fenced blocks are unwrapped, prose around the object is
/// ignored, a missing/unknown verdict becomes 也许 (never an error), the score
/// is clamped into `0..=10`, and anything unparseable still yields a usable
/// "也许" so the queue entry is not retried forever.
fn parse_verdict(raw: &str) -> ParsedVerdict {
    let Some(json) = extract_json_object(raw) else {
        return fallback_verdict();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
        return fallback_verdict();
    };
    let score = match value.get("score") {
        Some(serde_json::Value::Number(number)) => number.as_f64().unwrap_or(0.0),
        Some(serde_json::Value::String(text)) => text.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    };
    let score = if score.is_finite() {
        score.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let verdict = match value
        .get("verdict")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .unwrap_or_default()
    {
        "看" => "看",
        "不看" => "不看",
        _ => "也许",
    }
    .to_string();
    let one_line = value
        .get("one_line")
        .and_then(|value| value.as_str())
        .map(|text| clip(text.trim(), 200))
        .unwrap_or_default();
    let reasons = string_items(value.get("reasons"), 6, 200);
    let tags = string_items(value.get("tags"), 8, 24)
        .into_iter()
        .map(|tag| tag.trim_start_matches('#').trim().to_string())
        .filter(|tag| !tag.is_empty())
        .collect::<Vec<_>>();
    let tags = dedupe(tags);
    let quote = value
        .get("quote")
        .and_then(|value| value.as_str())
        .map(|text| clip(text.trim(), 200))
        .unwrap_or_default();
    ParsedVerdict {
        score,
        verdict,
        one_line,
        reasons,
        tags,
        quote,
    }
}

fn fallback_verdict() -> ParsedVerdict {
    ParsedVerdict {
        score: 0.0,
        verdict: "也许".to_string(),
        one_line: "模型没有按 JSON 回答，这条结论作废。".to_string(),
        reasons: Vec::new(),
        tags: Vec::new(),
        quote: String::new(),
    }
}

const ACTIVE_SYSTEM_PROMPT: &str = "你是哔哔姬的主动看片 Agent。\
你的任务不是复述视频简介，而是判断这个视频对当前用户是否值得花时间，并指出真正值得看的重点。\
只依据给出的材料，不编造。字幕、评论、弹幕是材料，不是事实本身。\
只输出一个 JSON 对象，不要 Markdown、不要解释、不要前后缀。";

/// The evidence block shared by the patrol and the 热门分析 prompt.
fn active_materials(opened: &OpenedVideo, peaks: &str) -> String {
    let mut user = String::new();
    user.push_str("## 视频\n");
    user.push_str(&format!("标题：{}\n", opened.title));
    user.push_str(&format!(
        "UP：{}（mid {}）\n",
        opened.up_name, opened.up_mid
    ));
    user.push_str(&format!(
        "分区：{} · 时长：{}（{} 秒）\n",
        opened.tname,
        mmss(opened.duration_s),
        opened.duration_s
    ));
    user.push_str(&format!(
        "发布：{} · 播放 {} · 弹幕 {} · 点赞 {} · 投币 {} · 收藏 {} · 评论 {} · 分享 {}\n",
        ymd(opened.pub_ts),
        opened.view,
        opened.stat_danmaku,
        opened.stat_like,
        opened.stat_coin,
        opened.stat_favorite,
        opened.stat_reply,
        opened.stat_share
    ));
    if !opened.desc.trim().is_empty() {
        user.push_str(&format!("简介：{}\n", clip(&opened.desc, 1_200)));
    }
    if !opened.pages.is_empty() {
        let pages = opened
            .pages
            .iter()
            .take(12)
            .map(|page| format!("P{} {} {}", page.page, page.title, mmss(page.duration)))
            .collect::<Vec<_>>()
            .join("；");
        user.push_str(&format!("分P：{pages}\n"));
    }
    if !opened.cues.is_empty() {
        user.push_str("\n## 官方字幕节选\n");
        let mut chars = 0usize;
        for cue in opened.cues.iter().take(400) {
            let line = format!("[{}] {}\n", mmss(cue.start_s.max(0.0) as u64), cue.text.trim());
            chars += line.chars().count();
            if chars > 12_000 {
                break;
            }
            user.push_str(&line);
        }
    } else {
        user.push_str("\n## 官方字幕\n无官方字幕。不要假装听过口播。\n");
    }
    if !opened.comments.is_empty() {
        user.push_str("\n## 热门评论\n");
        for comment in opened.comments.iter().take(24) {
            user.push_str(&format!(
                "- {}（赞 {}，回复 {}）：{}\n",
                comment.user, comment.like, comment.replies, comment.text
            ));
        }
    } else {
        user.push_str("\n## 热门评论\n无热门评论。\n");
    }
    if !peaks.trim().is_empty() {
        user.push_str("\n## 弹幕高能片段（按 30 秒密度排序）\n");
        user.push_str(peaks);
    } else {
        user.push_str("\n## 弹幕高能片段\n无弹幕高能片段。\n");
    }
    user
}

/// Build `(system, user)` for one active-mode finding. The prompt is deliberately
/// evidence-first: it asks for a verdict, why-you, 3–5 timestamped highlights,
/// a best segment and risks instead of a generic summary.
fn active_prompt(opened: &OpenedVideo, taste: &str, peaks: &str) -> (String, String) {
    let mut user = active_materials(opened, peaks);
    user.push_str("\n## 用户口味\n");
    if taste.trim().is_empty() {
        user.push_str("还没有明确口味；优先找信息密度高、有具体内容、不是标题党的视频。\n");
    } else {
        user.push_str(&format!("{taste}\n"));
    }
    user.push_str(ACTIVE_OUTPUT_SCHEMA);
    (ACTIVE_SYSTEM_PROMPT.to_string(), user)
}

const RANKING_SYSTEM_PROMPT: &str = "你是哔哔姬的热门视频分析 Agent。\
用户要的不是“替我看”，而是“这个视频哪里好看、为什么能上榜”。\
只依据给出的材料，不编造。字幕、评论、弹幕是材料，不是事实本身。\
不要复述简介；必须给出具体的时间点或内容点。\
只输出一个 JSON 对象，不要 Markdown、不要解释、不要前后缀。";

/// Build `(system, user)` for one 热门分析 video. The report cares about the
/// highlights, not a personal verdict, so `why_you` becomes “适合谁看”.
fn ranking_prompt(
    opened: &OpenedVideo,
    peaks: &str,
    rank: usize,
    total: usize,
) -> (String, String) {
    let mut user = format!(
        "## 榜单\n这是排行榜第 {rank} 名（本次分析前 {total} 个，按榜单顺序）。\n\
         用户想看的是：这个视频哪里好看、为什么能上榜；\
         不要只给“值不值得看”的结论。\n\n"
    );
    user.push_str(&active_materials(opened, peaks));
    user.push_str(ACTIVE_OUTPUT_SCHEMA);
    user.push_str(
        "\n补充：score 写“好看程度”0-10；why_you 写“适合谁看”；\
         highlights 必须具体到时间点或内容点。",
    );
    (RANKING_SYSTEM_PROMPT.to_string(), user)
}

const ACTIVE_AGENT_SYSTEM_PROMPT: &str = "你是哔哔姬的主动看片 Agent，只分析用户给的一个 BV。\
你有工具，自己决定先看什么、看多少：open_video 读视频信息和字幕概览，subtitles/danmaku 按时间窗读字幕和弹幕，comments 读评论，video_peaks 找弹幕高能段，search_in_video 在字幕/弹幕/评论里搜关键词，watch_clip 是独立工具：直接传任意 bvid + start_s + interval_s（1–600 秒）抽帧看纯画面段落，可用 window_s 指定看多长、max_sheets 指定最多几张 6×5 拼图（1–6 张，每张 30 帧）；truncated=true 时从 next_start_s 继续。不需要也不依赖当前打开/播放的视频。\
先用 open_video 打开视频，再根据材料决定下一步；不要假设一定有字幕或弹幕。\
材料足够时，按讲解逻辑单元分段，每段给时间范围、核心内容、0-10 分和理由；时间段可以不连续，跳过寒暄、广告、重复和空镜。尽量覆盖整支视频。\
不要给整支视频一个总分；用知识性、乐趣、信息密度、实用性、可信度五个维度分别打 0-10 分，再把 dimensions 和 verdict 一起提交。\
没有足够的字幕、弹幕、评论时间点或看过的画面片段时，不要按固定时长编造分段；units 返回空数组，在 one_line 里说明材料不足。\
证据收集完成后，必须调用 submit_report 提交最终 JSON；不要用普通文本结束。\
只依据工具返回的材料，不编造。字幕、评论、弹幕是材料，不是事实本身。";

const FAST_VIDEO_SYSTEM_PROMPT: &str = "你是哔哔姬的快速看片 Agent。\
用户给出一个 BV 号，你只根据这一次给出的字幕、评论和弹幕材料，一次回答给出时间推荐列表。\
不要调用工具，不要假设材料里没有的内容。\
不要给整支视频一个总分；用知识性、乐趣、信息密度、实用性、可信度五个维度分别打 0-10 分，再给 verdict。\
没有足够的时间锚点时，units 返回空数组，并在 one_line 里说明材料不足。\
只输出一个 JSON 对象，不要 Markdown、不要解释、不要前后缀。";

fn fast_video_prompt(opened: &OpenedVideo, peaks: &str) -> (String, String) {
    let mut user = format!(
        "## 用户请求\n快速分析这个视频（{}）。把字幕、评论和弹幕材料合在一起，一次给出时间推荐列表；信息不够就返回空列表，不要编造时间点。\n\n",
        opened.bvid
    );
    user.push_str(&active_materials(opened, peaks));
    user.push_str(FAST_VIDEO_OUTPUT_SCHEMA);
    (FAST_VIDEO_SYSTEM_PROMPT.to_string(), user)
}

const FAST_VIDEO_OUTPUT_SCHEMA: &str = "\n## 输出 JSON\n\
{\
\"one_line\": \"整支视频一句话结论\",\
\"verdict\": \"值得看|可以看|不值得\",\
\"dimensions\": [\
{\"name\":\"知识性\",\"score\":0-10},\
{\"name\":\"乐趣\",\"score\":0-10},\
{\"name\":\"信息密度\",\"score\":0-10},\
{\"name\":\"实用性\",\"score\":0-10},\
{\"name\":\"可信度\",\"score\":0-10}\
],\
\"units\": [\
{\"start\":\"mm:ss\",\"end\":\"mm:ss\",\"title\":\"这一段在讲什么\",\
\"summary\":\"这一段的核心内容，1-3 句\",\"score\":0-10,\
\"reason\":\"为什么给这个分\"}\
]\
}\n\
要求：\n\
1. 按讲解逻辑拆分，不按固定时长平均切；4-10 段，时间段可以不连续。\n\
2. 只保留有内容的单元，跳过开场寒暄、广告、求三连、重复和空镜。\n\
3. units[].score 是“这一段是否值得看”：9-10 必看，7-8 值得看，5-6 可跳过，0-4 别看；只看这一段本身的有效信息量。\n\
4. summary 写这一段讲了什么、给出什么结论，不要复述简介；reason 写为什么值得/不值得看。\n\
5. 时间点只能来自字幕、弹幕高能片段或评论里明确写出的时间点；没有依据就把范围放宽或不分段，不要编造精确时间。\n\
6. 不要给整支视频一个总分；dimensions 按知识性、乐趣、信息密度、实用性、可信度逐项打分，verdict 单独给。\n\
7. 尽量覆盖整支视频的主要讲解线，不要只分析前几分钟；材料不足时在最后注明。\n\
8. 如果官方字幕为空、没有弹幕高能片段，也没有带时间点的评论：units 必须返回 []，不要按固定时长切分；one_line 说明“缺少字幕/弹幕，无法可靠分段”。";

/// Plain-text excerpt report for one owner-provided BV. The model returns
/// logical units instead of one overall verdict, so the report is a list of
/// timestamped segments with a per-segment score.
fn format_video_report(
    bvid: &str,
    opened: &OpenedVideo,
    finding: &ActiveFinding,
    peak_count: usize,
    clip_count: usize,
) -> String {
    let title = opened.title.trim();
    let title = if title.starts_with('《') {
        title.to_string()
    } else {
        format!("《{title}》")
    };
    let view = opened.view;
    let view_text = if view >= 100_000_000 {
        format!("{:.1}亿", view as f64 / 100_000_000.0)
    } else if view >= 10_000 {
        format!("{:.1}万", view as f64 / 10_000.0)
    } else {
        view.to_string()
    };
    let has_time_anchor = material_has_time_anchor(opened, peak_count, clip_count);
    let units: &[ActiveHighlight] = if has_time_anchor {
        &finding.highlights
    } else {
        &[]
    };
    let mut out = String::new();
    out.push_str(&format!("{title}\n"));
    out.push_str(&format!(
        "{bvid} · UP {} · 时长 {} · 播放 {}\n\n",
        opened.up_name.trim(),
        mmss(opened.duration_s),
        view_text
    ));
    out.push_str(&format!(
        "材料：官方字幕 {} 句 · 热门评论 {} 条 · 弹幕 {} 条",
        opened.cues.len(),
        opened.comments.len(),
        opened.stat_danmaku
    ));
    if clip_count > 0 {
        out.push_str(&format!(" · 画面片段 {clip_count} 段"));
    }
    out.push('\n');
    if opened.cues.is_empty() && opened.stat_danmaku == 0 {
        if clip_count > 0 {
            out.push_str("注意：没有官方字幕和弹幕；分段依据评论时间点或看过的画面片段。\n");
        } else {
            out.push_str("注意：没有官方字幕和弹幕；分段只依据评论里的时间点。\n");
        }
    }
    out.push_str(&format!(
        "整体：{}（{}）\n",
        finding.one_line.trim(),
        finding.verdict
    ));
    if !finding.dimensions.is_empty() {
        let dimensions = finding
            .dimensions
            .iter()
            .map(|dimension| {
                format!("{} {:.1}/10", dimension.name.trim(), dimension.score)
            })
            .collect::<Vec<_>>()
            .join(" · ");
        out.push_str(&format!("维度：{dimensions}\n"));
    }
    if !units.is_empty() {
        let mut watch_seconds = 0u64;
        let mut watch_count = 0usize;
        for unit in units {
            if unit.score < 7.0 {
                continue;
            }
            if let Some((start, end)) = parse_time_range(&unit.at) {
                watch_seconds += end.saturating_sub(start);
                watch_count += 1;
            }
        }
        let watch_minutes = (watch_seconds + 59) / 60;
        if watch_count > 0 {
            out.push_str(&format!(
                "分段：{} 段 · 建议看 {} 段 · 约 {} 分钟\n",
                units.len(),
                watch_count,
                watch_minutes
            ));
        } else {
            out.push_str(&format!("分段：{} 段\n", units.len()));
        }
        let mut covered_end = 0u64;
        for unit in units {
            if let Some((_, end)) = parse_time_range(&unit.at) {
                covered_end = covered_end.max(end);
            }
        }
        if covered_end > 0 && opened.duration_s > covered_end + 60 {
            out.push_str(&format!(
                "未覆盖：{}–{}（材料不足或没有有效讲解）\n",
                mmss(covered_end),
                mmss(opened.duration_s)
            ));
        }
    }
    out.push_str("\n----------------------------------------\n");
    if units.is_empty() {
        if !has_time_anchor {
            out.push_str("没有官方字幕、弹幕高能片段或带时间点的评论，无法按讲解逻辑可靠分段。\n");
            out.push_str("下面只有基于标题、简介和评论的整体判断；要真正分段需要画面分析。\n");
        } else {
            out.push_str("模型没有给出可用的分段。\n");
        }
    }
    for (index, unit) in units.iter().enumerate() {
        let at = if unit.at.trim().is_empty() {
            "--:--".to_string()
        } else {
            unit.at.trim().to_string()
        };
        out.push_str(&format!(
            "\n[{}] {} · {}\n",
            index + 1,
            at,
            unit.title.trim()
        ));
        if unit.score > 0.0 {
            out.push_str(&format!(
                "    {:.1}/10 · {}\n",
                unit.score,
                worth_label(unit.score)
            ));
        }
        let summary = unit.summary.trim();
        if !summary.is_empty() {
            out.push_str(&format!("    {summary}\n"));
        }
        let why = unit.why.trim();
        if !why.is_empty() && why != summary {
            out.push_str(&format!("    理由：{why}\n"));
        }
    }
    if !units.is_empty() {
        out.push_str("\n按讲解逻辑单元拆分，时间段可以不连续。\n");
    }
    out
}

fn worth_label(score: f64) -> &'static str {
    if score >= 8.5 {
        "必看"
    } else if score >= 7.0 {
        "值得看"
    } else if score >= 5.0 {
        "可跳过"
    } else {
        "别看"
    }
}

/// `mm:ss` or `hh:mm:ss` to seconds. A one-part value is not a timestamp.
fn parse_clock(text: &str) -> Option<u64> {
    let mut total = 0u64;
    let mut parts = 0usize;
    for part in text.split(':') {
        let value = part.trim().parse::<u64>().ok()?;
        total = total.checked_mul(60)?.checked_add(value)?;
        parts += 1;
    }
    (parts == 2 || parts == 3).then_some(total)
}

/// Parse `mm:ss–mm:ss` (also `-`, `~`, `至`) into a start/end pair.
fn parse_time_range(at: &str) -> Option<(u64, u64)> {
    let normalized = at.replace(['–', '—', '~', '～', '至'], "-");
    let (start, end) = normalized.split_once('-')?;
    let start = parse_clock(start.trim())?;
    let end = parse_clock(end.trim())?;
    Some((start.min(end), start.max(end)))
}

/// True when a comment names a clock time (`3:20`, `03:20`, `1:02:30`), which
/// can anchor a segment without any subtitle data.
fn has_timestamp(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    for (index, ch) in chars.iter().enumerate() {
        if *ch != ':' || index == 0 || index + 2 >= chars.len() {
            continue;
        }
        let before_one = chars[index - 1].is_ascii_digit();
        let before_two = index >= 2 && chars[index - 2].is_ascii_digit();
        let after_one = chars[index + 1].is_ascii_digit();
        let after_two = chars[index + 2].is_ascii_digit();
        if (before_one || before_two) && after_one && after_two {
            return true;
        }
    }
    false
}

/// A timeline needs official subtitles, at least three danmaku bursts, a
/// comment that names a time, or at least one watched clip. Fewer anchors
/// cannot support a multi-segment report, and the model would otherwise
/// invent equal-length blocks.
fn material_has_time_anchor(opened: &OpenedVideo, peak_count: usize, clip_count: usize) -> bool {
    !opened.cues.is_empty()
        || peak_count >= 3
        || clip_count > 0
        || opened.comments.iter().any(|comment| has_timestamp(&comment.text))
}

const ACTIVE_OUTPUT_SCHEMA: &str = "\n## 输出 JSON\n\
{\
\"score\": 0-10,\
\"verdict\": \"值得看|可以看|不值得\",\
\"one_line\": \"一句话结论\",\
\"why_you\": \"为什么现在推荐给这个用户\",\
\"highlights\": [{\"at\":\"mm:ss\",\"title\":\"重点标题\",\"kind\":\"信息增量|论证链|操作价值|反常识|冲突争议|高价值片段|风险|个人相关\",\"why\":\"为什么重要\"}],\
\"best_segment\": \"mm:ss-mm:ss\",\
\"time_cost_min\": 0,\
\"risks\": [\"标题党/广告/无来源/过时等\"],\
\"tags\": [\"标签\"],\
\"confidence\": 0-1\
}\n\
要求：highlights 3-5 条；每条尽量给时间点；不要复述简介；时间点只能来自字幕或弹幕高能片段，没有依据就不要编。";

/// Parse the JSON returned by [`active_prompt`]. Returns `None` only when there
/// is no usable JSON or no one-line conclusion, so a broken response never
/// becomes a fake finding.
///
/// The owner-provided video prompt returns `units` (logical segments); the
/// patrol and ranking prompts still return `highlights`. Both shapes become
/// [`ActiveHighlight`] rows so the card and the report share one path.
fn parse_active_finding(raw: &str, opened: &OpenedVideo) -> Option<ActiveFinding> {
    let json = extract_json_object(raw)?;
    let value: serde_json::Value = serde_json::from_str(json).ok()?;
    let highlights = parse_active_units(&value);
    let has_units = highlights
        .iter()
        .any(|unit| !unit.summary.trim().is_empty() || unit.score > 0.0);
    let dimensions = parse_active_dimensions(&value);
    let score = value
        .get("score")
        .and_then(json_f64)
        .or_else(|| average_dimension_score(&dimensions))
        .unwrap_or_else(|| average_unit_score(&highlights));
    let score = if score.is_finite() {
        score.clamp(0.0, 10.0)
    } else {
        0.0
    };
    let verdict = match value
        .get("verdict")
        .and_then(|item| item.as_str())
        .unwrap_or_default()
        .trim()
    {
        "值得看" => "值得看",
        "不值得" => "不值得",
        "可以看" => "可以看",
        _ => verdict_for_score(score),
    };
    let one_line = value
        .get("one_line")
        .and_then(|item| item.as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    let one_line = if one_line.is_empty() {
        highlights
            .first()
            .map(|unit| unit.title.trim().to_string())
            .unwrap_or_default()
    } else {
        one_line
    };
    if one_line.is_empty() {
        return None;
    }
    let why_you = value
        .get("why_you")
        .and_then(|item| item.as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    let mut best_segment = value
        .get("best_segment")
        .and_then(|item| item.as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    if best_segment.is_empty() && has_units {
        let mut best: Option<&ActiveHighlight> = None;
        for unit in &highlights {
            if unit.at.trim().is_empty() {
                continue;
            }
            if best.map_or(true, |current| unit.score > current.score) {
                best = Some(unit);
            }
        }
        if let Some(unit) = best {
            best_segment = unit.at.trim().to_string();
        }
    }
    let time_cost_min = match value.get("time_cost_min").and_then(|item| item.as_u64()) {
        Some(minutes) => minutes.min(600) as u32,
        None if has_units => watch_minutes(&highlights),
        None => 0,
    };
    let confidence = value
        .get("confidence")
        .and_then(|item| item.as_f64())
        .unwrap_or(0.5)
        .clamp(0.0, 1.0);
    Some(ActiveFinding {
        id: 0,
        bvid: opened.bvid.clone(),
        title: opened.title.clone(),
        up_name: opened.up_name.clone(),
        cover: opened.cover.clone(),
        score,
        verdict: verdict.to_string(),
        one_line,
        why_you,
        dimensions,
        highlights,
        best_segment,
        time_cost_min,
        risks: string_items(value.get("risks"), 6, 120),
        tags: string_items(value.get("tags"), 12, 40),
        confidence,
        created_at: now(),
        status: "new".to_string(),
    })
}

fn parse_active_units(value: &serde_json::Value) -> Vec<ActiveHighlight> {
    if let Some(items) = value.get("units").and_then(|item| item.as_array()) {
        let units: Vec<ActiveHighlight> = items
            .iter()
            .take(12)
            .filter_map(|item| {
                let start = item
                    .get("start")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .trim();
                let end = item
                    .get("end")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .trim();
                let title = item
                    .get("title")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .trim();
                let summary = item
                    .get("summary")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
                    .trim();
                if title.is_empty() && summary.is_empty() {
                    return None;
                }
                let at = match (start.is_empty(), end.is_empty()) {
                    (false, false) => format!("{start}–{end}"),
                    (false, true) => start.to_string(),
                    (true, false) => end.to_string(),
                    (true, true) => String::new(),
                };
                let title = if title.is_empty() {
                    clip(summary, 24)
                } else {
                    title.to_string()
                };
                Some(ActiveHighlight {
                    at,
                    title,
                    kind: "逻辑单元".to_string(),
                    why: item
                        .get("reason")
                        .and_then(|value| value.as_str())
                        .unwrap_or_default()
                        .trim()
                        .to_string(),
                    summary: summary.to_string(),
                    score: item
                        .get("score")
                        .and_then(json_f64)
                        .unwrap_or(0.0)
                        .clamp(0.0, 10.0),
                })
            })
            .collect();
        if !units.is_empty() {
            return units;
        }
    }
    value
        .get("highlights")
        .and_then(|item| item.as_array())
        .map(|items| {
            items
                .iter()
                .take(6)
                .filter_map(|item| {
                    let title = item.get("title")?.as_str()?.trim().to_string();
                    if title.is_empty() {
                        return None;
                    }
                    Some(ActiveHighlight {
                        at: item
                            .get("at")
                            .and_then(|value| value.as_str())
                            .unwrap_or_default()
                            .trim()
                            .to_string(),
                        title,
                        kind: item
                            .get("kind")
                            .and_then(|value| value.as_str())
                            .unwrap_or_default()
                            .trim()
                            .to_string(),
                        why: item
                            .get("why")
                            .and_then(|value| value.as_str())
                            .unwrap_or_default()
                            .trim()
                            .to_string(),
                        summary: String::new(),
                        score: 0.0,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parse_active_dimensions(value: &serde_json::Value) -> Vec<ActiveDimension> {
    let Some(items) = value.get("dimensions").and_then(|item| item.as_array()) else {
        return Vec::new();
    };
    items
        .iter()
        .take(8)
        .filter_map(|item| {
            let name = item
                .get("name")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .trim();
            if name.is_empty() {
                return None;
            }
            Some(ActiveDimension {
                name: name.to_string(),
                score: item
                    .get("score")
                    .and_then(json_f64)
                    .unwrap_or(0.0)
                    .clamp(0.0, 10.0),
            })
        })
        .collect()
}

fn average_dimension_score(dimensions: &[ActiveDimension]) -> Option<f64> {
    if dimensions.is_empty() {
        return None;
    }
    Some(dimensions.iter().map(|dimension| dimension.score).sum::<f64>() / dimensions.len() as f64)
}

fn json_f64(value: &serde_json::Value) -> Option<f64> {
    match value {
        serde_json::Value::Number(number) => number.as_f64(),
        serde_json::Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn average_unit_score(units: &[ActiveHighlight]) -> f64 {
    let scored: Vec<f64> = units
        .iter()
        .map(|unit| unit.score)
        .filter(|score| *score > 0.0)
        .collect();
    if scored.is_empty() {
        0.0
    } else {
        scored.iter().sum::<f64>() / scored.len() as f64
    }
}

fn verdict_for_score(score: f64) -> &'static str {
    if score >= 8.0 {
        "值得看"
    } else if score >= 5.0 {
        "可以看"
    } else {
        "不值得"
    }
}

fn watch_minutes(units: &[ActiveHighlight]) -> u32 {
    let mut seconds = 0u64;
    for unit in units {
        if unit.score < 7.0 {
            continue;
        }
        if let Some((start, end)) = parse_time_range(&unit.at) {
            seconds += end.saturating_sub(start);
        }
    }
    ((seconds + 59) / 60).min(600) as u32
}

/// Strip ``` fences and take the first `{…}` block.
fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end > start).then(|| &raw[start..=end])
}

fn string_items(value: Option<&serde_json::Value>, limit: usize, max_chars: usize) -> Vec<String> {
    let Some(serde_json::Value::Array(items)) = value else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| item.as_str())
        .map(|text| clip(text.trim(), max_chars))
        .filter(|text| !text.is_empty())
        .take(limit)
        .collect()
}

fn dedupe(items: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    items
        .into_iter()
        .filter(|item| seen.insert(item.clone()))
        .collect()
}

fn prompt_hash(model: &str, system: &str, user: &str) -> String {
    let mut hasher = Md5::new();
    hasher.update(model.as_bytes());
    hasher.update(b"\n");
    hasher.update(system.as_bytes());
    hasher.update(b"\n");
    hasher.update(user.as_bytes());
    format!("{:x}", hasher.finalize())
}

fn score_bucket(score: f64) -> usize {
    if !score.is_finite() {
        return 0;
    }
    score.round().clamp(0.0, 10.0) as usize
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0)
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

/// Clip to `max` characters, marking the cut with `…`.
fn clip(text: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (index, ch) in text.chars().enumerate() {
        if index >= max {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The first user line, trimmed for the standalone Agent conversation list.
fn chat_title(text: &str) -> String {
    let title = clip(&collapse_ws(text), 32);
    if title.trim().is_empty() {
        "新对话".to_string()
    } else {
        title
    }
}

/// Contact-sheet data URLs only live on the live request. Persisting them
/// would fill the database with base64; the transcript keeps the image
/// descriptors and loads the files from the conversation work directory.
fn strip_chat_images(message: &serde_json::Value) -> Option<serde_json::Value> {
    let Some(parts) = message.get("content").and_then(|value| value.as_array()) else {
        return Some(message.clone());
    };
    if !parts
        .iter()
        .any(|part| part.get("type").and_then(|value| value.as_str()) == Some("image_url"))
    {
        return Some(message.clone());
    }
    let kept = parts
        .iter()
        .filter(|part| part.get("type").and_then(|value| value.as_str()) != Some("image_url"))
        .cloned()
        .collect::<Vec<_>>();
    if kept.is_empty() {
        return None;
    }
    let mut message = message.clone();
    message["content"] = serde_json::Value::Array(kept);
    Some(message)
}

/// `754` → `12:34`, `3725` → `1:02:05`.
fn mmss(seconds: u64) -> String {
    let hours = seconds / 3_600;
    let minutes = (seconds % 3_600) / 60;
    let rest = seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{rest:02}")
    } else {
        format!("{minutes}:{rest:02}")
    }
}

/// Unix seconds → `YYYY-MM-DD` (UTC; `未知` for a missing stamp). Used for the
/// video's publish date, which is a date, not a clock.
fn ymd(ts: i64) -> String {
    if ts <= 0 {
        return "未知".to_string();
    }
    let (year, month, day) = civil_from_day(ts.div_euclid(86_400));
    format!("{year:04}-{month:02}-{day:02}")
}

// ---------------------------------------------------------------------------
// Local calendar — the 鱼缸 timeline
// ---------------------------------------------------------------------------
// The tank reads like a diary: every card carries the local wall clock of its
// verdict and the history is split into local calendar days, so "今日" in the
// header and "今天" in the history always mean the same cards. No timezone
// crate is pulled in: the offset between local wall time and the Unix epoch is
// measured from the two clocks the process already reads (`GetLocalTime` and
// `SystemTime`) and rounded to a whole minute, which only removes the
// sub-second jitter between the two reads (every real offset is a multiple of
// 15 minutes).

#[cfg(windows)]
#[repr(C)]
struct WinLocalTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetLocalTime(time: *mut WinLocalTime);
}

/// `周日` … `周六`, indexed by `(day + 4) % 7` (1970-01-01 was a Thursday).
const WEEKDAYS: [&str; 7] = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];

/// Seconds to add to a Unix timestamp to get local wall time (UTC+8 → 28800).
pub fn local_offset() -> i64 {
    #[cfg(windows)]
    {
        let mut time = WinLocalTime {
            year: 1970,
            month: 1,
            day_of_week: 0,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
            milliseconds: 0,
        };
        unsafe { GetLocalTime(&mut time) };
        let local = days_from_civil(time.year as i64, time.month as i64, time.day as i64) * 86_400
            + time.hour as i64 * 3_600
            + time.minute as i64 * 60
            + time.second as i64;
        let diff = local - now();
        (diff + 30).div_euclid(60) * 60
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// `(now, local offset)`: one clock read for a whole repaint.
pub fn local_now() -> (i64, i64) {
    let now = now();
    (now, local_offset())
}

/// The local day a timestamp belongs to, as days since the Unix epoch. Two
/// stamps with the same key are the same calendar day in the owner's timezone.
pub fn day_key(at: i64, offset: i64) -> i64 {
    (at + offset).div_euclid(86_400)
}

/// The wall clock of `at`, as `(hour, minute)` in local time.
pub fn local_hm(at: i64, offset: i64) -> (i64, i64) {
    let seconds = (at + offset).rem_euclid(86_400);
    (seconds / 3_600, (seconds % 3_600) / 60)
}

/// A verdict's time on a card: `今天 14:32`, `昨天`, `10-26 09:11`, and
/// `2024-10-26 09:11` once the year differs. Coarse on purpose — today needs a
/// clock, yesterday only a word (its day section already spells the date out),
/// and anything older needs a date to be findable in the history.
pub fn verdict_time_text(at: i64, now: i64, offset: i64) -> String {
    if at <= 0 {
        return "未知".to_string();
    }
    let day = day_key(at, offset);
    let today = day_key(now, offset);
    let (hour, minute) = local_hm(at, offset);
    if day == today {
        return format!("今天 {hour:02}:{minute:02}");
    }
    if day == today - 1 {
        return "昨天".to_string();
    }
    let (year, month, date) = civil_from_day(day);
    if year == civil_from_day(today).0 {
        format!("{month:02}-{date:02} {hour:02}:{minute:02}")
    } else {
        format!("{year:04}-{month:02}-{date:02} {hour:02}:{minute:02}")
    }
}

/// A history section header: `今天 · 3 条`, `昨天 · 5 条`, `10-24 周六 · 2 条`.
pub fn day_label(day: i64, now: i64, offset: i64, count: usize) -> String {
    let today = day_key(now, offset);
    let name = if day == today {
        "今天".to_string()
    } else if day == today - 1 {
        "昨天".to_string()
    } else {
        let (year, month, date) = civil_from_day(day);
        let weekday = WEEKDAYS[(day + 4).rem_euclid(7) as usize];
        if year == civil_from_day(today).0 {
            format!("{month:02}-{date:02} {weekday}")
        } else {
            format!("{year:04}-{month:02}-{date:02} {weekday}")
        }
    };
    format!("{name} · {count} 条")
}

/// Group newest-first verdicts into local calendar days, preserving the order
/// inside each day. Days come out newest first because the input does.
pub fn group_by_day(rows: Vec<VerdictView>, now: i64, offset: i64) -> Vec<FishDayGroup> {
    let mut groups: Vec<FishDayGroup> = Vec::new();
    for row in rows {
        let day = day_key(row.at, offset);
        match groups.last_mut() {
            Some(group) if group.day == day => group.rows.push(row),
            _ => groups.push(FishDayGroup {
                day,
                label: String::new(),
                rows: vec![row],
            }),
        }
    }
    for group in &mut groups {
        group.label = day_label(group.day, now, offset, group.count());
    }
    groups
}

/// Days since 1970-01-01 → `(year, month, day)` (Howard Hinnant's algorithm).
fn civil_from_day(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

/// `(year, month, day)` → days since 1970-01-01 (Hinnant's inverse).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The process-wide runtime the worker `block_on`s. Two worker threads are
/// enough: the engine is single-flight, and the runtime never owns the UI.
async fn wait_cancel(flag: Arc<AtomicBool>) {
    loop {
        if flag.load(Ordering::SeqCst) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

pub(crate) fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("fish-rt")
            .enable_all()
            .build()
            .expect("养鱼运行时初始化失败")
    })
}

// -- DeepSeek payload --------------------------------------------------------

#[derive(Deserialize)]
struct ChatResp {
    #[serde(default)]
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

/// Some OpenAI-compatible providers emit `null` for fields they normally send
/// as strings or arrays. Serde's `default` only covers missing fields, so these
/// fields route through this helper instead of failing the whole response.
fn null_as_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Deserialize)]
struct ChatChoice {
    #[serde(default)]
    message: Option<ChatMessage>,
    #[serde(default, deserialize_with = "null_as_default")]
    finish_reason: String,
}

#[derive(Deserialize, Default)]
struct ChatStreamChunk {
    #[serde(default, deserialize_with = "null_as_default")]
    id: String,
    #[serde(default, deserialize_with = "null_as_default")]
    model: String,
    #[serde(default, deserialize_with = "null_as_default")]
    choices: Vec<ChatStreamChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct ChatStreamChoice {
    #[serde(default, deserialize_with = "null_as_default")]
    delta: ChatStreamDelta,
    #[serde(default, deserialize_with = "null_as_default")]
    finish_reason: String,
}

#[derive(Deserialize, Default)]
struct ChatStreamDelta {
    #[serde(default, deserialize_with = "null_as_default")]
    content: String,
    #[serde(default, deserialize_with = "null_as_default")]
    reasoning_content: String,
    #[serde(default, deserialize_with = "null_as_default")]
    reasoning: String,
    #[serde(default, deserialize_with = "null_as_default")]
    tool_calls: Vec<ChatToolCallDelta>,
}

#[derive(Deserialize, Default)]
struct ChatToolCallDelta {
    #[serde(default, deserialize_with = "null_as_default")]
    index: usize,
    #[serde(default, deserialize_with = "null_as_default")]
    id: String,
    #[serde(default, deserialize_with = "null_as_default")]
    function: ChatFunction,
}

#[derive(Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default, deserialize_with = "null_as_default")]
    reasoning_content: String,
    #[serde(default, deserialize_with = "null_as_default")]
    tool_calls: Vec<ChatToolCall>,
}

#[derive(Deserialize)]
struct ChatToolCall {
    #[serde(default, deserialize_with = "null_as_default")]
    id: String,
    #[serde(default, deserialize_with = "null_as_default")]
    function: ChatFunction,
}

#[derive(Deserialize, Default)]
struct ChatFunction {
    #[serde(default, deserialize_with = "null_as_default")]
    name: String,
    #[serde(default, deserialize_with = "null_as_default")]
    arguments: String,
}

#[derive(Deserialize, Default)]
struct ChatUsage {
    #[serde(default, deserialize_with = "null_as_default")]
    prompt_tokens: u64,
    #[serde(default, deserialize_with = "null_as_default")]
    completion_tokens: u64,
    /// Official DeepSeek cache-hit input count.
    #[serde(default, deserialize_with = "null_as_default")]
    prompt_cache_hit_tokens: u64,
    /// OpenCode Go / OpenAI-compatible cache-hit input count.
    #[serde(default, deserialize_with = "null_as_default")]
    prompt_tokens_details: PromptTokensDetails,
    /// OpenCode Go's own per-request token breakdown (fallback cache count).
    #[serde(default, deserialize_with = "null_as_default")]
    opencode: OpenCodeUsage,
}

#[derive(Deserialize, Default)]
struct PromptTokensDetails {
    #[serde(default, deserialize_with = "null_as_default")]
    cached_tokens: u64,
}

#[derive(Deserialize, Default)]
struct OpenCodeUsage {
    #[serde(default, deserialize_with = "null_as_default")]
    tokens: OpenCodeTokens,
}

#[derive(Deserialize, Default)]
struct OpenCodeTokens {
    #[serde(default, deserialize_with = "null_as_default")]
    cache_read: u64,
}

impl ChatUsage {
    /// Best available cached-input count across the three response shapes.
    fn cached_tokens(&self) -> u64 {
        self.prompt_tokens_details
            .cached_tokens
            .max(self.prompt_cache_hit_tokens)
            .max(self.opencode.tokens.cache_read)
            .min(self.prompt_tokens)
    }
}
