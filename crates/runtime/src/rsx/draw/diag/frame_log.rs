//! `RSX_ENG_FRAMELOG_GATE=<file>`: when that file appears, it is removed and the next frame's
//! draws are logged, each with its target, depth buffer, pipeline and textures. One frame of a
//! running game, when something in it says so.

use std::fmt::Write;
use std::path::PathBuf;

use super::view::{Draw, View, units};

/// A flip presents twice, so a frame of the game may be the second of two.
const FRAMES: u32 = 2;
const LINES: u32 = 6000;

pub struct FrameLog {
    gate: PathBuf,
    /// The first frame to log.
    from: Option<u32>,
    lines: u32,
}

impl FrameLog {
    pub const fn new(gate: PathBuf) -> Self {
        Self {
            gate,
            from: None,
            lines: 0,
        }
    }

    /// Frame `frame` has ended. The line that says the log is armed, if it is.
    pub fn present(&mut self, frame: u32) -> Option<String> {
        std::fs::remove_file(&self.gate).ok()?;
        let from = frame.wrapping_add(1);
        self.from = Some(from);
        self.lines = 0;
        Some(format!("[framelog] armed for frame {from}"))
    }

    pub fn draw(&mut self, v: &View, draw: &Draw) -> Option<String> {
        if v.frame.wrapping_sub(self.from?) >= FRAMES || self.lines == LINES {
            return None;
        }
        let target = draw.targets.color().first()?;
        let target = v.surfaces.get(*target).copied().unwrap_or_default();
        let depth = draw.targets.depth().and_then(|z| v.depths.get(z));
        let mut s = format!(
            "[framelog] f{} d{} prim {} n {} tgt {}:{:08X} {}x{} fmt {} cm {:X} z {:08X} pipe {} fp {:016x} |",
            v.frame,
            self.lines,
            draw.primitive,
            draw.count,
            target.location,
            target.offset,
            target.w,
            target.h,
            target.format,
            draw.rs.color_mask,
            depth.map_or(0, |z| z.offset),
            draw.pipeline,
            draw.fp_hash
        );
        self.lines += 1;
        for u in units(draw.bound) {
            let t = v.rsx.texture(u);
            let _ = write!(
                s,
                " t{u} {}:{:08X} {}x{} f{:02X} L{} p{} r{:04X} w{:08X} b{:08X}<",
                t.location,
                t.offset,
                t.width,
                t.height,
                t.format,
                t.mipmaps,
                t.pitch,
                t.remap & 0xFFFF,
                t.wrap,
                t.border_color
            );
            // Memory, whatever target sits at the address, unless the engine bound the GPU's.
            let _ = if draw.from_gpu >> u & 1 == 0 {
                write!(s, "G")
            } else {
                write!(s, "{}", v.holders(t.location, t.offset))
            };
        }
        Some(s)
    }
}
