//! Player-window state that should survive a restart.
//!
//! Everything here is *window* state (volume, mute, speed, aspect, brightness,
//! audio-only, topmost, 弹幕 visibility, and the last chosen stream). It lives
//! in its own `player_state.json` under [`biibiagent::paths::root`] so a player
//! restart does not have to rewrite `settings.json` and so the 单曲循环 flag
//! stays in core settings where the shell owns it.
//!
//! Saves are debounced: [`SaveDebouncer`] is a pure deadline tracker the engine
//! ticks once per loop, so a brightness drag or a volume wheel burst writes one
//! file after the interaction settles instead of one file per event.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// File name inside `biibiagent::paths::root()`.
pub const FILE_NAME: &str = "player_state.json";

/// Default debounce window for [`SaveDebouncer`].
pub const SAVE_DEBOUNCE: Duration = Duration::from_millis(450);

/// Persisted window/stream state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerState {
    /// 0..=100; the audio engine is started with this value.
    pub volume: u8,
    pub muted: bool,
    /// 0.1..=10.0. Applied before the decoder/audio sessions open.
    pub speed: f32,
    /// [`crate::gpu::AspectMode`] value (0 适应, 1 填充, 2 拉伸).
    pub aspect: u8,
    /// 0.4..=2.0 picture-only brightness, 1.0 = 100%.
    pub brightness: f32,
    pub audio_only: bool,
    pub topmost: bool,
    pub danmaku_visible: bool,
    /// Show the five-line debug panel on the video window (性能 tab switch).
    pub stats: bool,
    /// Last explicitly selected video stream (`qn` + `codecid`).
    pub quality_qn: Option<i64>,
    pub quality_codecid: Option<i64>,
    /// Last explicitly selected DASH audio track index.
    pub audio_index: Option<usize>,
    /// Last user-resized player client size in 96-DPI units. `None` means the
    /// window opens at the default size.
    pub window_width: Option<u32>,
    pub window_height: Option<u32>,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self {
            volume: 80,
            muted: false,
            speed: 1.0,
            aspect: 0,
            brightness: 1.0,
            audio_only: false,
            topmost: false,
            danmaku_visible: true,
            stats: false,
            quality_qn: None,
            quality_codecid: None,
            audio_index: None,
            window_width: None,
            window_height: None,
        }
    }
}

impl PlayerState {
    /// Load and normalise; a missing or corrupt file yields the defaults.
    pub fn load() -> Self {
        Self::load_from(&state_path())
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(data) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(mut state) = serde_json::from_str::<Self>(&data) else {
            return Self::default();
        };
        state.normalise();
        state
    }

    /// Write the current state under the app root.
    pub fn save(&self) -> Result<()> {
        self.save_to(&state_path())
    }

    /// Serialise to `path` through a sibling temporary file so a killed player
    /// cannot leave a half-written JSON document behind.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        let mut state = self.clone();
        state.normalise();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("create player state directory {}", parent.display())
                })?;
            }
        }
        let data = serde_json::to_string_pretty(&state).context("serialise player state")?;
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, data)
            .with_context(|| format!("write {}", temporary.display()))?;
        std::fs::rename(&temporary, path).with_context(|| format!("replace {}", path.display()))?;
        Ok(())
    }

    /// Clamp every value to the range the UI can actually name. Idempotent:
    /// loading a normalised file yields the same state again.
    pub fn normalise(&mut self) {
        self.volume = self.volume.min(100);
        self.speed = crate::speed::clamp(self.speed);
        if !self.brightness.is_finite() {
            self.brightness = 1.0;
        }
        self.brightness = self.brightness.clamp(0.4, 2.0);
        if self.aspect > 2 {
            self.aspect = 0;
        }
        if !matches!(self.quality_codecid, Some(7 | 12 | 13)) {
            self.quality_codecid = None;
        }
        if !matches!(self.quality_qn, Some(qn) if qn > 0) {
            self.quality_qn = None;
        }
        let valid_window = matches!(
            (self.window_width, self.window_height),
            (Some(width), Some(height))
                if (320..=16_384).contains(&width) && (180..=16_384).contains(&height)
        );
        if !valid_window {
            self.window_width = None;
            self.window_height = None;
        }
    }
}

/// `player_state.json` beside `settings.json`.
pub fn state_path() -> PathBuf {
    let mut path = biibiagent::paths::root();
    path.push(FILE_NAME);
    path
}

/// Deadline tracker for debounced writes. Nothing here touches the disk, so
/// the deadline logic is unit-testable without a player window.
#[derive(Debug, Default)]
pub struct SaveDebouncer {
    dirty: bool,
    deadline: Option<Instant>,
}

impl SaveDebouncer {
    /// Record a change and push the write deadline out by `delay`. A burst of
    /// changes therefore produces one write after the last change.
    pub fn mark(&mut self, now: Instant, delay: Duration) {
        self.dirty = true;
        self.deadline = Some(now + delay);
    }

    /// True exactly once per marked change once the deadline has passed.
    pub fn due(&mut self, now: Instant) -> bool {
        if !self.dirty {
            return false;
        }
        if self
            .deadline
            .map(|deadline| now >= deadline)
            .unwrap_or(true)
        {
            self.dirty = false;
            self.deadline = None;
            true
        } else {
            false
        }
    }

    /// Force the next [`Self::due`] to report true (used on shutdown).
    #[allow(dead_code)]
    pub fn flush_now(&mut self) {
        if self.dirty {
            self.deadline = Some(Instant::now());
        }
    }

    #[allow(dead_code)]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
}


