//! What the draw engine tells about itself when asked, by environment variables read once at its
//! start:
//!
//! - `RSX_ENG_STATS=1`: every 120 presents, where the draws went and what the caches did
//!   ([`stats`]). A larger number is the presents between two reports.
//! - `RSX_HITCH=<ms>`: one line for each frame that took longer ([`hitch`]). On Android 50 unless
//!   it says `off`.
//! - `RSX_ENG_VERIFY=<bits>`: the caches' shortcuts checked against guest memory. 1 textures and 2
//!   geometry the write watch called unchanged, 4 vertex blocks, 8 texture units a program samples
//!   that have nothing bound ([`units`]). The caches do the first three.
//! - `RSX_ENGINE_PASS_DUMP=<dir>`: a frame's passes as pictures ([`pass_dump`]).
//! - `RSX_ENG_FRAMELOG_GATE=<file>`: when that file appears, the next frame's draws are logged
//!   ([`frame_log`]).
//! - `RSX_ENGINE_SHADER_DUMP=<dir>`: each new pipeline's programs ([`shader_dump`]).
//!
//! The engine tests [`watchers::g_rsx_diag`] before each call or count, so with nothing asked for a
//! draw pays for a few untaken branches.

pub mod counts;
pub mod frame_log;
pub mod hitch;
pub mod pass_dump;
pub mod shader_dump;
pub mod stats;
#[cfg(test)]
mod tests;
pub mod units;
pub mod view;
pub mod watchers;

pub use watchers::{clear, draw, frame, present, report, start, verify_say};

use std::ffi::OsString;
use std::path::PathBuf;

/// Bits of `g_rsx_diag`.
pub mod flag {
    /// Counts and stage times for the report.
    pub const STATS: u32 = 1;
    /// Counts and the times of rare events for the hitch line.
    pub const HITCH: u32 = 1 << 1;
    /// Something wants to see every draw, clear and present.
    pub const DRAWS: u32 = 1 << 2;
    pub const SHADERS: u32 = 1 << 3;
    /// Where the bits of `RSX_ENG_VERIFY` start.
    pub const VERIFY_SHIFT: u32 = 8;
    /// Every cached texture's bytes, though the write watch saw no write to them.
    pub const VERIFY_TEX: u32 = 1 << VERIFY_SHIFT;
    /// A vertex block against a fresh conversion, at every draw.
    pub const VERIFY_GEOM: u32 = 2 << VERIFY_SHIFT;
    pub const VERIFY_BLOCK: u32 = 4 << VERIFY_SHIFT;
    pub const VERIFY_UNITS: u32 = 8 << VERIFY_SHIFT;
    pub const VERIFY: u32 = 0xF << VERIFY_SHIFT;
}

/// Whether any of `bits` was asked for.
#[inline]
#[must_use]
pub fn on(bits: u32) -> bool {
    watchers::g_rsx_diag.load(std::sync::atomic::Ordering::Relaxed) & bits != 0
}

/// What was asked for.
#[derive(Debug, Default)]
pub struct Config {
    pub stats: bool,
    /// Frames of this many milliseconds and more are hitches.
    pub hitch_ms: Option<u64>,
    /// The bits of `RSX_ENG_VERIFY`.
    pub verify: u32,
    pub passes: Option<pass_dump::Options>,
    pub frame_gate: Option<PathBuf>,
    pub shaders: Option<PathBuf>,
}

/// The number a value starts with, decimal or `0x` hexadecimal.
fn number(v: &OsString) -> Option<u64> {
    let v = v.to_str()?.trim_start();
    let (digits, radix) = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => (hex, 16),
        None => (v, 10),
    };
    let end = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    u64::from_str_radix(&digits[..end], radix).ok()
}

impl Config {
    /// What the variables `get` finds ask for.
    pub fn new(get: impl Fn(&str) -> Option<OsString>) -> Self {
        let word = |k: &str| {
            let n = get(k).as_ref().and_then(number)?;
            Some(u32::try_from(n).unwrap_or(u32::MAX))
        };
        let path = |k: &str| get(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        Self {
            stats: get("RSX_ENG_STATS").is_some(),
            // A value that is no number, such as `off`, turns the line off.
            hitch_ms: get("RSX_HITCH")
                .map_or_else(|| cfg!(target_os = "android").then_some(50), |v| number(&v)),
            verify: word("RSX_ENG_VERIFY").unwrap_or(0) & 0xF,
            passes: path("RSX_ENGINE_PASS_DUMP").map(|dir| pass_dump::Options {
                dir,
                min_draws: word("RSX_ENGINE_PASS_DUMP_MINDRAWS").unwrap_or(1),
                after_s: word("RSX_ENGINE_PASS_DUMP_AFTER").unwrap_or(0),
                max_passes: word("RSX_ENGINE_PASS_DUMP_MAX").unwrap_or(64),
                each_draw: get("RSX_ENGINE_PASS_DUMP_DRAWS").is_some(),
            }),
            frame_gate: path("RSX_ENG_FRAMELOG_GATE"),
            shaders: path("RSX_ENGINE_SHADER_DUMP"),
        }
    }

    /// The bits the engine tests.
    #[must_use]
    pub fn flags(&self) -> u32 {
        let verify = self.verify << flag::VERIFY_SHIFT;
        let draws =
            self.passes.is_some() || self.frame_gate.is_some() || verify & flag::VERIFY_UNITS != 0;
        [
            (self.stats, flag::STATS),
            (self.hitch_ms.is_some(), flag::HITCH),
            (draws, flag::DRAWS),
            (self.shaders.is_some(), flag::SHADERS),
        ]
        .into_iter()
        .filter_map(|(on, bit)| on.then_some(bit))
        .fold(verify, |a, b| a | b)
    }
}
