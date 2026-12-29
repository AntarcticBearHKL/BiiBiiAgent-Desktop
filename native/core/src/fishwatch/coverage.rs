//! 覆盖率与盲区文案: how much of the video the fish actually read, and what it
//! could not read.
//!
//! Coverage is measured in **seconds of the timeline covered by timed
//! material**, never in characters: a transcript with 4 000 characters that
//! only covers the first two minutes of a 40-minute video is 5 %, not 100 %.
//! Sampled frames are reported separately and never inflate the speech number.

use crate::fishwatch::steps::{StepId, StepReport};
use crate::fishwatch::Gathered;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coverage {
    /// 0.0–1.0: union of timed speech intervals / duration.
    pub fraction: f64,
    /// 0.0–1.0: sampled-frame span / duration (visual only).
    pub visual_fraction: f64,
    /// User-facing blind-spot sentence(s).
    pub note: String,
}

/// Union of `[start, end]` intervals clipped to `duration`, in seconds.
pub fn covered_seconds(intervals: &[(f64, f64)], duration: f64) -> f64 {
    if duration <= 0.0 {
        return 0.0;
    }
    let mut spans: Vec<(f64, f64)> = intervals
        .iter()
        .map(|(start, end)| (start.max(0.0), end.min(duration)))
        .filter(|(start, end)| end > start)
        .collect();
    if spans.is_empty() {
        return 0.0;
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut total = 0.0;
    let (mut start, mut end) = spans[0];
    for (next_start, next_end) in spans.into_iter().skip(1) {
        if next_start <= end {
            end = end.max(next_end);
        } else {
            total += end - start;
            start = next_start;
            end = next_end;
        }
    }
    total += end - start;
    total.min(duration)
}

/// Compute the coverage line from the gathered material and the step reports.
pub fn compute(gathered: &Gathered, steps: &[StepReport]) -> Coverage {
    let duration = gathered.meta.duration_s as f64;
    let speech_intervals: Vec<(f64, f64)> = gathered
        .transcript_segments
        .iter()
        .map(|segment| (segment.start_s, segment.end_s))
        .collect();
    let speech = if duration > 0.0 {
        covered_seconds(&speech_intervals, duration) / duration
    } else {
        0.0
    };
    let ok = |id: StepId| steps.iter().any(|step| step.id == id && step.is_ok());
    let selected = |id: StepId| steps.iter().any(|step| step.id == id);

    let mut visual = 0.0;
    if let Some(frames) = &gathered.frames {
        if duration > 0.0 {
            visual = ((frames.frames as f64) * frames.interval_s / duration).min(1.0);
        }
    }

    let mut notes: Vec<String> = Vec::new();
    if speech > 0.0 {
        notes.push(format!(
            "官方字幕覆盖 {:.0}% 的时长（{} 段逐句）",
            speech * 100.0,
            gathered.transcript_segments.len()
        ));
    } else if ok(StepId::Subtitle) {
        notes.push("官方接口没有给出字幕".to_string());
    } else {
        notes.push("未取到口播，只按标题与评论判断".to_string());
    }

    if ok(StepId::Frames) {
        if let Some(frames) = &gathered.frames {
            notes.push(format!(
                "画面为抽样：{} 张 / 每 {:.0} 秒 1 帧，不代表完整观看",
                frames.frames, frames.interval_s
            ));
        }
        if let Some(report) = steps
            .iter()
            .find(|step| step.id == StepId::Frames && !step.reason.is_empty())
        {
            notes.push(report.reason.clone());
        }
    } else if selected(StepId::Frames) {
        notes.push("画面未取到".to_string());
    }

    if gathered.comments.is_empty() {
        notes.push("没有拿到评论".to_string());
    }

    Coverage {
        fraction: speech.clamp(0.0, 1.0),
        visual_fraction: visual,
        note: notes.join("；"),
    }
}


