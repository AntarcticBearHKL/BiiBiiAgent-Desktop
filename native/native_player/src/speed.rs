//! Playback speed: the 0.1倍–10倍 range, the wheel's stop table, and the
//! `atempo` chain large factors need (one filter only accepts 0.5–2.0, so
//! 0.1倍 and 10倍 are built from several stages).

/// Slowest playback the panel can select.
pub const MIN: f32 = 0.1;
/// Fastest playback the panel can select.
pub const MAX: f32 = 10.0;

/// Horizontal distance between adjacent wheel stops at scale 1.0. The wheel
/// can show roughly nine stops at once; the rest scroll under the selection
/// window.
pub const WHEEL_GAP: f32 = 52.0;

/// Every stop on the speed wheel, slowest first. Below 1.0倍 each 0.1倍 is a
/// stop; above it the stops widen so fast playback stays usable. Adjacent
/// stops are always one equal wheel step apart.
pub const TICKS: [f32; 21] = [
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    8.0, 9.0, 10.0,
];

/// Index of the stop nearest to `value`, clamped to the wheel's ends.
pub fn index_of(value: f32) -> usize {
    let value = clamp(value);
    TICKS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a - value)
                .abs()
                .partial_cmp(&(*b - value).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| index)
        .unwrap_or(TICKS.len() - 1)
}

/// The stop at `index`, clamped to the wheel's ends.
pub fn from_index(index: i32) -> f32 {
    let last = (TICKS.len() - 1) as i32;
    TICKS[index.clamp(0, last) as usize]
}

/// Move `value` by `steps` wheel stops, clamped to the supported range.
pub fn stepped(value: f32, steps: i32) -> f32 {
    from_index(index_of(value) as i32 + steps)
}

/// Snap to the nearest wheel stop, clamped to 0.1–10.
pub fn snap(value: f32) -> f32 {
    from_index(index_of(value) as i32)
}

/// Clamp a requested speed to the supported range; non-finite values fall
/// back to normal speed.
pub fn clamp(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(MIN, MAX)
    } else {
        1.0
    }
}

/// Readout / chip label: `0.1倍`, `1.0倍`, `1.25倍`, `1.5倍`, `2.0倍`, `10.0倍`.
pub fn label(value: f32) -> String {
    let value = clamp(value);
    let rounded = value.round();
    if (value - rounded).abs() < 0.005 {
        format!("{value:.1}倍")
    } else {
        let text = format!("{value:.2}");
        let text = text.trim_end_matches('0').trim_end_matches('.');
        format!("{text}倍")
    }
}

/// ffmpeg audio filter for one speed, or `None` at normal speed. A single
/// `atempo` instance only accepts 0.5–2.0, so extremes are chained:
/// 0.1倍 → 0.5·0.5·0.5·0.8 and 10倍 → 2·2·2·1.25.
pub fn atempo(speed: f64) -> Option<String> {
    if !speed.is_finite() || (speed - 1.0).abs() < 0.001 {
        return None;
    }
    let mut remaining = (speed as f32).clamp(MIN, MAX) as f64;
    let mut stages = Vec::new();
    while remaining > 2.0 + 1e-9 {
        stages.push(2.0);
        remaining /= 2.0;
    }
    while remaining < 0.5 - 1e-9 {
        stages.push(0.5);
        remaining /= 0.5;
    }
    if (remaining - 1.0).abs() > 0.001 {
        stages.push(remaining);
    }
    if stages.is_empty() {
        None
    } else {
        Some(
            stages
                .iter()
                .map(|rate| format!("atempo={rate:.6}"))
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}


