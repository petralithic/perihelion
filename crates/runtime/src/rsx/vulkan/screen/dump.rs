//! `PS3RECOMP_VK_DUMP=PATH`: frames as PPM files. A path with a number in it (`frame_%04u.ppm`) keeps
//! each, another only the last. `PS3RECOMP_VK_DUMP_EVERY=N` takes every N-th, for a long run without a
//! window; `PS3RECOMP_VK_DUMP_GATE=FILE` only while that file is there, for a short stretch of every frame.

use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;

pub(super) struct Dump {
    path: Option<String>,
    every: u32,
    gate: Option<PathBuf>,
}

impl Dump {
    pub fn new() -> Self {
        let every = std::env::var("PS3RECOMP_VK_DUMP_EVERY").ok();
        Self {
            path: std::env::var("PS3RECOMP_VK_DUMP").ok(),
            every: every
                .and_then(|v| v.trim().parse().ok())
                .map_or(1, |n: u32| n.max(1)),
            gate: std::env::var_os("PS3RECOMP_VK_DUMP_GATE").map(PathBuf::from),
        }
    }

    pub const fn is_on(&self) -> bool {
        self.path.is_some()
    }

    /// Whether it takes frame `n`, counted from 1.
    pub fn wants(&self, n: u32) -> bool {
        self.is_on()
            && (n - 1).is_multiple_of(self.every)
            && self.gate.as_ref().is_none_or(|g| g.exists())
    }

    pub fn write(&self, rgba: &[u8], size: [u32; 2], n: u32) {
        let Some(path) = &self.path else { return };
        let path = numbered(path, n / self.every);
        if let Err(e) = File::create(&path).and_then(|f| ppm(f, rgba, size)) {
            eprintln!("[RSX vulkan] cannot write the frame dump {path}: {e}");
        }
    }
}

/// `path` with its first `%u` or `%d` (`%04u`: at least four digits, zeros in front) made `n`.
pub(super) fn numbered(path: &str, n: u32) -> String {
    let Some((before, rest)) = path.split_once('%') else {
        return path.to_owned();
    };
    let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let (width, after) = rest.split_at(digits);
    let Some(after) = after.strip_prefix(['u', 'd']) else {
        return path.to_owned();
    };
    let wide = width.parse().unwrap_or(0);
    if width.starts_with('0') {
        format!("{before}{n:0wide$}{after}")
    } else {
        format!("{before}{n:wide$}{after}")
    }
}

/// In one write: one a pixel took 170 ms a frame.
pub(super) fn ppm(mut to: impl Write, rgba: &[u8], [w, h]: [u32; 2]) -> io::Result<()> {
    let mut all = format!("P6\n{w} {h}\n255\n").into_bytes();
    let (pixels, _) = rgba.as_chunks::<4>();
    all.reserve(pixels.len() * 3);
    all.extend(pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]));
    to.write_all(&all)
}
