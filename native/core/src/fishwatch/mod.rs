//! 看片 steps: the auditable skeleton between "a feed card" and "a verdict".
//!
//! The design rule is that every channel the fish uses is one step with an id, a
//! label, an estimate, an outcome and a reason when it did not run. A tier is
//! only a preset of step ids; the UI may edit each switch, which makes the run
//! "自定义" without changing the code path.
//!
//! This module owns no UI and reads no settings: [`WatchConfig`] is built by
//! `fish.rs` from `settings.json`, and the UI only ever sees [`WatchOutcome`]
//! (specifically its [`Evidence`]).

// The module surface is consumed by `fish.rs` and (from phase 1's UI pass) by
// `main.rs`; a few helpers exist for the next phase before their call site.

pub mod agent;
pub mod agent_tools;
pub mod comments;
// The tool surface lives beside the steps it describes: the UI catalog can
// never drift from the engine's actual step list.
pub mod montage;
pub mod poster;
pub mod preview;
pub mod tool;
pub use tool::{tool_catalog, ToolSpec};
pub mod cost;
pub mod coverage;
pub mod evidence;
pub mod frames;
pub mod keywords;
pub mod media_cache;
pub mod proc;
pub mod steps;
pub mod transcript;
pub mod websearch;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bilibili::{Conclusion, OutlineSection, Session};
use crate::fishwatch::comments::{CommentItem, DanmakuPeak};
use crate::fishwatch::cost::CostBook;
use crate::fishwatch::evidence::{Evidence, StepRecord};
use crate::fishwatch::steps::{Step, StepFuture, StepId, StepOutput, StepReport};
use crate::fishwatch::transcript::{ConclusionGate, Segment};

pub use crate::fishwatch::steps::{ProgressHook, StepProgress};

// ---------------------------------------------------------------------------
// Tiers and per-step selection
// ---------------------------------------------------------------------------

/// Which steps one run uses. The five tiers are presets; `custom` is whatever
/// the owner left switched on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSelection {
    pub meta: bool,
    pub subtitle: bool,
    pub outline: bool,
    pub comments: bool,
    pub frames: bool,
}

impl Default for StepSelection {
    /// T1, the shipped default.
    fn default() -> Self {
        Self::for_tier(1)
    }
}

impl StepSelection {
    /// The preset for one tier id (`0..=4`); an unknown id is T1.
    pub fn for_tier(tier: u32) -> Self {
        match tier {
            0 => StepSelection {
                meta: true,
                ..StepSelection::none()
            },
            1 => StepSelection {
                meta: true,
                subtitle: true,
                comments: true,
                ..StepSelection::none()
            },
            2 => StepSelection {
                meta: true,
                subtitle: true,
                outline: true,
                comments: true,
                ..StepSelection::none()
            },
            3 => StepSelection {
                meta: true,
                comments: true,
                ..StepSelection::none()
            },
            4 => StepSelection {
                meta: true,
                comments: true,
                frames: true,
                ..StepSelection::none()
            },
            _ => StepSelection::for_tier(1),
        }
    }

    pub fn none() -> Self {
        StepSelection {
            meta: false,
            subtitle: false,
            outline: false,
            comments: false,
            frames: false,
        }
    }

    /// A run with exactly one channel, used by the manual tool tester in the
    /// 养鱼 工具台. The real watch plan never builds this shape.
    pub fn only(id: StepId) -> Self {
        let mut selection = StepSelection::none();
        match id {
            StepId::Meta => selection.meta = true,
            StepId::Subtitle => selection.subtitle = true,
            StepId::Outline => selection.outline = true,
            StepId::Comments => selection.comments = true,
            StepId::Frames => selection.frames = true,
        }
        selection
    }

    /// The tier this exact combination matches, if any. `None` = 自定义.
    pub fn get(&self, id: StepId) -> bool {
        match id {
            StepId::Meta => self.meta,
            StepId::Subtitle => self.subtitle,
            StepId::Outline => self.outline,
            StepId::Comments => self.comments,
            StepId::Frames => self.frames,
        }
    }

    /// Step ids in execution order. Meta first because every other step reads
    /// `aid`/`cid` from it; frames last because it is the slow one.
    pub fn ids(&self) -> Vec<StepId> {
        StepId::ALL.into_iter().filter(|id| self.get(*id)).collect()
    }

    /// A run with no steps would still ask DeepSeek for a verdict on nothing;
    /// this keeps the UI from producing that state.
    pub fn is_empty(&self) -> bool {
        self.ids().is_empty()
    }
}

// ---------------------------------------------------------------------------
// Configuration (built by fish.rs from settings.json)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionOptions {
    /// `low` | `original` for the OpenAI-compatible image payload.
    pub detail: String,
    /// Images per request (the API can take more; batching keeps each prompt
    /// small and makes a bad batch auditable).
    pub batch: usize,
    /// Sampled-frame interval in seconds; `0` keeps automatic sampling.
    pub interval_s: u64,
}

impl Default for VisionOptions {
    fn default() -> Self {
        VisionOptions {
            detail: "low".to_string(),
            batch: 10,
            interval_s: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepseekOptions {
    pub key: String,
    pub model: String,
    pub endpoint: String,
}

impl Default for DeepseekOptions {
    fn default() -> Self {
        DeepseekOptions {
            key: String::new(),
            model: "deepseek-v4.1-flash".to_string(),
            endpoint: "https://opencode.ai/zen/go/v1/chat/completions".to_string(),
        }
    }
}

/// Everything a run may use, snapshotted once. `online` reflects whether a
/// Bilibili session exists; the steps that need one pre-flight-skip with
/// `未登录` instead of failing mid-run.
#[derive(Clone, Debug)]
pub struct WatchConfig {
    pub selection: StepSelection,
    pub online: bool,
    pub vision: VisionOptions,
    pub deepseek: DeepseekOptions,
    pub work_dir: PathBuf,
    pub ffmpeg: String,
}

impl Default for WatchConfig {
    fn default() -> Self {
        WatchConfig {
            selection: StepSelection::default(),
            online: false,
            vision: VisionOptions::default(),
            deepseek: DeepseekOptions::default(),
            work_dir: std::env::temp_dir().join("biibiagent-fishwatch"),
            ffmpeg: "ffmpeg".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Meta {
    pub bvid: String,
    pub cid: u64,
    pub aid: i64,
    pub title: String,
    pub up_mid: u64,
    pub up_name: String,
    pub duration_s: u64,
    pub view: u64,
    pub pub_ts: i64,
    pub cover: String,
    pub tname: String,
    pub desc: String,
}

/// One video's material, accumulated by the steps.
#[derive(Clone, Debug, Default)]
pub struct Gathered {
    pub meta: Meta,
    pub summary: String,
    pub outline: Vec<OutlineSection>,
    pub transcript: String,
    pub transcript_source: String,
    pub transcript_segments: Vec<Segment>,
    pub comments: Vec<CommentItem>,
    pub danmaku: Vec<DanmakuPeak>,
    pub frames: Option<FrameGathered>,
    /// `conclusion/get` payload, cached for the outline step.
    pub conclusion: Option<Conclusion>,
}

/// What the frame step produced (phase 3; kept here so coverage and the prompt
/// share one shape).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameGathered {
    pub frames: usize,
    pub interval_s: f64,
    pub video_bytes: u64,
    pub image_bytes: u64,
    pub observations: String,
    pub batches: usize,
    pub tokens: u64,
}

// ---------------------------------------------------------------------------
// Runtime context
// ---------------------------------------------------------------------------

/// Mutable context one run threads through its steps. Owned (not borrowed) so
/// the boxed step futures keep ordinary lifetimes.
#[derive(Clone)]
pub struct WatchCtx {
    pub config: WatchConfig,
    pub session: Option<Arc<Session>>,
    pub http: reqwest::Client,
    pub conclusion_gate: Arc<ConclusionGate>,
    /// True while any player is playing/buffering. Vision waits before using
    /// the GPU, so watching a video does not stutter.
    pub playback_gate: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Live step updates for the UI. `None` for tests and headless runs.
    pub progress: Option<ProgressHook>,
    /// Set while one step is running, so `note()` can label its updates.
    pub current: Option<(StepId, usize, usize)>,
    /// Cooperative cancellation from the engine. Checked before each step and
    /// between vision batches; a cancelled run keeps its queue row.
    pub cancel: Option<Arc<AtomicBool>>,
    pub gathered: Gathered,
}

impl WatchCtx {
    pub fn new(config: WatchConfig, meta: Meta) -> Self {
        WatchCtx {
            config,
            session: None,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap_or_default(),
            conclusion_gate: Arc::new(ConclusionGate::default()),
            playback_gate: None,
            progress: None,
            current: None,
            cancel: None,
            gathered: Gathered {
                meta,
                ..Gathered::default()
            },
        }
    }

    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    pub fn with_gate(mut self, gate: Arc<ConclusionGate>) -> Self {
        self.conclusion_gate = gate;
        self
    }

    pub fn with_playback_gate(mut self, gate: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        self.playback_gate = Some(gate);
        self
    }

    pub fn with_progress(mut self, hook: ProgressHook) -> Self {
        self.progress = Some(hook);
        self
    }

    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// True when the engine asked this run to stop. A step should return a
    /// `skip_reason` containing `已取消` rather than inventing a failure.
    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .map(|flag| flag.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    /// Live detail for the currently running step (`画面 3/8 张`). No-op when
    /// there is no progress hook, so headless runs pay nothing.
    pub fn note(&self, detail: impl Into<String>) {
        let (Some(hook), Some((step, index, total))) = (&self.progress, self.current) else {
            return;
        };
        hook(StepProgress::running(step, index, total, detail));
    }
}

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

/// The steps this run will execute, plus the ones that were skipped before the
/// run started (with the reason that will be shown in the evidence panel).
pub struct WatchPlan {
    steps: Vec<Box<dyn Step>>,
    pre_skips: Vec<StepReport>,
}

impl WatchPlan {
    /// Resolve a config into an executable plan. Steps whose pre-flight check
    /// fails become `skipped` reports — never a silently shorter list.
    pub fn build(config: &WatchConfig) -> WatchPlan {
        let mut steps: Vec<Box<dyn Step>> = Vec::new();
        let mut pre_skips: Vec<StepReport> = Vec::new();
        for id in config.selection.ids() {
            let step = make_step(id, config);
            if let Some(reason) = step.skip(config) {
                crate::debug_log(&format!(
                    "fish step skipped id={} reason={}",
                    id.as_str(),
                    reason
                ));
                pre_skips.push(StepReport::skipped(id, reason.0));
                continue;
            }
            steps.push(step);
        }
        WatchPlan { steps, pre_skips }
    }

    /// Ceiling for the whole run: every step's own timeout plus a small margin
    /// for persistence. Frames make this much larger than the old fixed 75 s, which is the point.
    pub fn timeout(&self) -> Duration {
        let total: u64 = self.steps.iter().map(|step| step.timeout().as_secs()).sum();
        Duration::from_secs(total.saturating_add(30))
    }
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

fn make_step(id: StepId, config: &WatchConfig) -> Box<dyn Step> {
    match id {
        StepId::Meta => Box::new(MetaStep),
        StepId::Subtitle => Box::new(transcript::SubtitleStep),
        StepId::Outline => Box::new(transcript::OutlineStep),
        StepId::Comments => Box::new(comments::CommentsStep),
        StepId::Frames => Box::new(frames::FramesStep::new(config)),
    }
}

// ---------------------------------------------------------------------------
// Steps that live in this file
// ---------------------------------------------------------------------------

/// `meta`: feed metadata first, then `x/web-interface/wbi/view` when online.
pub struct MetaStep;

impl Step for MetaStep {
    fn id(&self) -> StepId {
        StepId::Meta
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(20)
    }

    fn run<'a>(&'a self, ctx: &'a mut WatchCtx) -> StepFuture<'a> {
        Box::pin(async move {
            let Some(session) = ctx.session.clone() else {
                return Ok(StepOutput {
                    detail: "feed 元数据".to_string(),
                    ..StepOutput::default()
                });
            };
            match session.fish_meta(&ctx.gathered.meta.bvid).await {
                Ok(meta) => {
                    let bytes = (meta.title.len()
                        + meta.up_name.len()
                        + meta.cover.len()
                        + meta.tname.len()
                        + meta.desc.len()) as u64;
                    let gathered = &mut ctx.gathered;
                    if !meta.title.trim().is_empty() {
                        gathered.meta.title = meta.title;
                    }
                    if meta.cid > 0 {
                        gathered.meta.cid = meta.cid;
                    }
                    if meta.aid != 0 {
                        gathered.meta.aid = meta.aid;
                    }
                    if meta.up_mid > 0 {
                        gathered.meta.up_mid = meta.up_mid;
                    }
                    if !meta.up_name.trim().is_empty() {
                        gathered.meta.up_name = meta.up_name;
                    }
                    if meta.duration_s > 0 {
                        gathered.meta.duration_s = meta.duration_s;
                    }
                    if meta.view > 0 {
                        gathered.meta.view = meta.view;
                    }
                    if meta.pub_ts > 0 {
                        gathered.meta.pub_ts = meta.pub_ts;
                    }
                    if !meta.cover.is_empty() {
                        gathered.meta.cover = meta.cover;
                    }
                    if !meta.tname.trim().is_empty() {
                        gathered.meta.tname = meta.tname;
                    }
                    if !meta.desc.trim().is_empty() {
                        gathered.meta.desc = meta.desc;
                    }
                    crate::debug_log(&format!(
                        "fish step id=meta cid={} duration_s={} tname={}",
                        ctx.gathered.meta.cid,
                        ctx.gathered.meta.duration_s,
                        ctx.gathered.meta.tname
                    ));
                    Ok(StepOutput {
                        detail: format!(
                            "cid={} · {} · {}",
                            ctx.gathered.meta.cid,
                            mmss(ctx.gathered.meta.duration_s),
                            if ctx.gathered.meta.tname.is_empty() {
                                "未知分区"
                            } else {
                                ctx.gathered.meta.tname.as_str()
                            }
                        ),
                        bytes,
                        ..StepOutput::default()
                    })
                }
                Err(err) => {
                    crate::debug_log(&format!(
                        "fish metadata bvid={} failed: {err:#}",
                        ctx.gathered.meta.bvid
                    ));
                    Ok(StepOutput {
                        detail: "feed 元数据（接口失败）".to_string(),
                        note: format!("元数据接口失败：{err:#}"),
                        ..StepOutput::default()
                    })
                }
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Live progress
// ---------------------------------------------------------------------------

/// Cost/coverage of the steps that have finished so far. This is what makes
/// the panel's `覆盖 42% · 12.3k tok` move while the fish is still watching.
fn progress_totals(gathered: &Gathered, reports: &[StepReport]) -> (f64, u64, u64, u64) {
    let coverage = coverage::compute(gathered, reports).fraction;
    let mut book = CostBook::default();
    for report in reports {
        book.add_step(report);
    }
    (coverage, book.ms, book.bytes, book.tokens)
}

fn publish_running(
    hook: &Option<ProgressHook>,
    gathered: &Gathered,
    reports: &[StepReport],
    config: &WatchConfig,
    id: StepId,
    index: usize,
    total: usize,
) {
    let Some(hook) = hook else { return };
    let (coverage, cost_ms, cost_bytes, cost_tokens) = progress_totals(gathered, reports);
    hook(StepProgress {
        step: id,
        index,
        total,
        state: "running",
        detail: String::new(),
        arguments: step_arguments(id, &gathered.meta, config),
        coverage,
        cost_ms,
        cost_bytes,
        cost_tokens,
        ..StepProgress::default()
    });
}

fn publish_finished(
    hook: &Option<ProgressHook>,
    gathered: &Gathered,
    reports: &[StepReport],
    config: &WatchConfig,
    report: &StepReport,
    index: usize,
    total: usize,
) {
    let Some(hook) = hook else { return };
    let (coverage, cost_ms, cost_bytes, cost_tokens) = progress_totals(gathered, reports);
    hook(StepProgress {
        step: report.id,
        index,
        total,
        state: report.state,
        detail: if report.is_ok() {
            report.detail.clone()
        } else {
            report.reason.clone()
        },
        arguments: step_arguments(report.id, &gathered.meta, config),
        output: step_output(report.id, gathered, report),
        ms: report.ms,
        bytes: report.bytes,
        tokens: report.tokens,
        coverage,
        cost_ms,
        cost_bytes,
        cost_tokens,
    });
}

/// The concrete call behind a watch step, printed as the tool card's
/// `调用参数`. It is deliberately small: the material itself is the result.
fn step_arguments(id: StepId, meta: &Meta, config: &WatchConfig) -> String {
    let value = match id {
        StepId::Meta => serde_json::json!({
            "tool": "meta",
            "bvid": meta.bvid,
            "cid": meta.cid,
        }),
        StepId::Subtitle => serde_json::json!({
            "tool": "subtitle",
            "bvid": meta.bvid,
            "cid": meta.cid,
            "source": "conclusion",
        }),
        StepId::Outline => serde_json::json!({
            "tool": "outline",
            "bvid": meta.bvid,
            "cid": meta.cid,
            "source": "conclusion",
        }),
        StepId::Comments => serde_json::json!({
            "tool": "comments",
            "bvid": meta.bvid,
            "aid": meta.aid,
            "cid": meta.cid,
            "sort": "likes",
        }),
        StepId::Frames => serde_json::json!({
            "tool": "frames",
            "bvid": meta.bvid,
            "cid": meta.cid,
            "interval_s": if config.vision.interval_s == 0 {
                "auto".to_string()
            } else {
                config.vision.interval_s.to_string()
            },
        }),
    };
    pretty_json(value)
}

/// The material a finished step actually produced, printed as the tool card's
/// `返回结果`. Text channels are clipped so one transcript cannot make every
/// one-second snapshot poll huge.
fn step_output(id: StepId, gathered: &Gathered, report: &StepReport) -> String {
    if report.state != "ok" {
        return pretty_json(serde_json::json!({
            "state": report.state,
            "reason": report.reason,
            "detail": report.detail,
        }));
    }
    let meta = &gathered.meta;
    let value = match id {
        StepId::Meta => serde_json::json!({
            "bvid": meta.bvid,
            "cid": meta.cid,
            "aid": meta.aid,
            "title": meta.title,
            "up_name": meta.up_name,
            "up_mid": meta.up_mid,
            "duration_s": meta.duration_s,
            "duration": mmss(meta.duration_s),
            "view": meta.view,
            "pub_ts": meta.pub_ts,
            "tname": meta.tname,
            "desc": clip_text(&meta.desc, 500),
        }),
        StepId::Subtitle => serde_json::json!({
            "source": if gathered.transcript_source.is_empty() {
                "unknown"
            } else {
                gathered.transcript_source.as_str()
            },
            "segments": gathered.transcript_segments.len(),
            "chars": gathered.transcript.chars().count(),
            "text": clip_text(&gathered.transcript, 3_000),
        }),
        StepId::Outline => serde_json::json!({
            "section_count": gathered.outline.len(),
            "sections": gathered
                .outline
                .iter()
                .map(|section| {
                    serde_json::json!({
                        "at": mmss(section.timestamp),
                        "title": section.title,
                        "points": section
                            .points
                            .iter()
                            .map(|point| serde_json::json!({
                                "at": mmss(point.timestamp),
                                "content": clip_text(&point.content, 200),
                            }))
                            .collect::<Vec<_>>(),
                    })
                })
                .collect::<Vec<_>>(),
        }),
        StepId::Comments => serde_json::json!({
            "comment_count": gathered.comments.len(),
            "comments": gathered
                .comments
                .iter()
                .take(12)
                .map(|comment| serde_json::json!({
                    "like": comment.like,
                    "text": clip_text(&comment.text, 160),
                }))
                .collect::<Vec<_>>(),
            "danmaku_peaks": gathered
                .danmaku
                .iter()
                .map(|peak| serde_json::json!({
                    "minute": peak.minute,
                    "count": peak.count,
                    "sample": clip_text(&peak.sample, 120),
                }))
                .collect::<Vec<_>>(),
        }),
        StepId::Frames => match &gathered.frames {
            Some(frames) => serde_json::json!({
                "frames": frames.frames,
                "batches": frames.batches,
                "interval_s": frames.interval_s,
                "video_bytes": frames.video_bytes,
                "image_bytes": frames.image_bytes,
                "tokens": frames.tokens,
                "observations": clip_text(&frames.observations, 3_000),
            }),
            None => serde_json::json!({
                "frames": 0,
                "detail": report.detail,
            }),
        },
    };
    pretty_json(value)
}

fn pretty_json(value: serde_json::Value) -> String {
    serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string())
}

fn clip_text(text: &str, max: usize) -> String {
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

// ---------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------

pub struct WatchRun {
    plan: WatchPlan,
    ctx: WatchCtx,
    started: Instant,
}

pub struct WatchOutcome {
    pub gathered: Gathered,
    pub evidence: Evidence,
}

impl WatchRun {
    pub fn new(ctx: WatchCtx) -> Self {
        let plan = WatchPlan::build(&ctx.config);
        WatchRun {
            plan,
            ctx,
            started: Instant::now(),
        }
    }

    pub fn timeout(&self) -> Duration {
        self.plan.timeout()
    }

    /// Execute every planned step. A step error is recorded and the run
    /// continues: one unavailable channel must not throw away the channels that
    /// did work.
    pub async fn execute(mut self) -> WatchOutcome {
        let hook = self.ctx.progress.clone();
        let total = self.plan.pre_skips.len() + self.plan.steps.len();
        let mut reports: Vec<StepReport> = Vec::with_capacity(total);
        let mut index = 0usize;

        // Pre-flight skips are part of the run's story: the panel must show
        // "画面未取到", not a shorter list of five steps.
        for report in self.plan.pre_skips.clone() {
            index += 1;
            reports.push(report.clone());
            publish_finished(
                &hook,
                &self.ctx.gathered,
                &reports,
                &self.ctx.config,
                &report,
                index,
                total,
            );
        }

        let steps: Vec<Box<dyn Step>> = std::mem::take(&mut self.plan.steps);
        for (offset, step) in steps.into_iter().enumerate() {
            index = self.plan.pre_skips.len() + offset + 1;
            let id = step.id();
            if self.ctx.cancelled() {
                let report = StepReport::skipped(id, "已取消");
                reports.push(report.clone());
                publish_finished(
                    &hook,
                    &self.ctx.gathered,
                    &reports,
                    &self.ctx.config,
                    &report,
                    index,
                    total,
                );
                continue;
            }
            let started = Instant::now();
            self.ctx.current = Some((id, index, total));
            publish_running(
                &hook,
                &self.ctx.gathered,
                &reports,
                &self.ctx.config,
                id,
                index,
                total,
            );
            let result = tokio::time::timeout(step.timeout(), step.run(&mut self.ctx)).await;
            self.ctx.current = None;
            let ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            let mut report = match result {
                Ok(Ok(output)) => {
                    if let Some(reason) = output.skip_reason.clone() {
                        let mut report = StepReport::skipped(id, reason);
                        report.bytes = output.bytes;
                        report.tokens = output.tokens;
                        report.detail = output.detail;
                        crate::debug_log(&format!(
                            "fish step id={} state=skipped ms={ms} reason={}",
                            id.as_str(),
                            report.reason
                        ));
                        report.ms = ms;
                        reports.push(report.clone());
                        publish_finished(
                            &hook,
                            &self.ctx.gathered,
                            &reports,
                            &self.ctx.config,
                            &report,
                            index,
                            total,
                        );
                        continue;
                    }
                    let mut report = StepReport::ok(id);
                    report.bytes = output.bytes;
                    report.tokens = output.tokens;
                    report.detail = output.detail;
                    if !output.note.is_empty() {
                        report.reason = output.note;
                    }
                    crate::debug_log(&format!(
                        "fish step id={} state=ok ms={ms} bytes={} tokens={} detail={}",
                        id.as_str(),
                        report.bytes,
                        report.tokens,
                        report.detail
                    ));
                    report
                }
                Ok(Err(err)) => {
                    let reason = format!("{err:#}");
                    crate::debug_log(&format!(
                        "fish step id={} state=failed ms={ms} reason={reason}",
                        id.as_str()
                    ));
                    StepReport::failed(id, reason)
                }
                Err(_) => {
                    let reason = format!("{} 超时（{}s）", id.label(), step.timeout().as_secs());
                    crate::debug_log(&format!(
                        "fish step id={} state=failed ms={ms} reason={reason}",
                        id.as_str()
                    ));
                    StepReport::failed(id, reason)
                }
            };
            report.ms = ms;
            // A failed step still contributes its measured time/bytes.
            reports.push(report.clone());
            publish_finished(
                &hook,
                &self.ctx.gathered,
                &reports,
                &self.ctx.config,
                &report,
                index,
                total,
            );
        }
        reports.sort_by_key(|report| {
            StepId::ALL
                .iter()
                .position(|id| *id == report.id)
                .unwrap_or(usize::MAX)
        });

        let coverage = coverage::compute(&self.ctx.gathered, &reports);
        let channels: Vec<&str> = reports
            .iter()
            .filter(|report| report.is_ok())
            .map(|report| report.id.as_str())
            .collect();
        let mut book = CostBook::default();
        for report in &reports {
            book.add_step(report);
        }
        let evidence = Evidence {
            channels: channels.join(","),
            coverage: coverage.fraction,
            coverage_note: coverage.note,
            cost_ms: book.ms,
            cost_bytes: book.bytes,
            cost_tokens: book.tokens,
            steps: reports.iter().map(StepRecord::from_report).collect(),
        };
        crate::debug_log(&format!(
            "fish watch done steps={} skipped={} channels={} coverage={:.2} bytes={} ms={}",
            reports.iter().filter(|report| report.is_ok()).count(),
            reports.iter().filter(|report| !report.is_ok()).count(),
            channels.join(","),
            coverage.fraction,
            evidence.cost_bytes,
            self.started.elapsed().as_millis()
        ));
        WatchOutcome {
            gathered: self.ctx.gathered,
            evidence,
        }
    }
}


