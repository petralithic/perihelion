//! `RSX_ENG_VERIFY=8`: texture units a program samples that have nothing bound.

use std::collections::HashSet;

use super::view::{Draw, View, units};

/// Each kind of unbound unit once, this many kinds.
const KINDS: usize = 512;

#[derive(Default)]
pub struct Unbound {
    seen: HashSet<(u32, u32, u32, bool)>,
}

impl Unbound {
    pub fn draw(&mut self, v: &View, draw: &Draw) -> Vec<String> {
        let mut lines = Vec::new();
        for u in units(draw.sampled).filter(|&u| draw.textures[u as usize] == 0) {
            let t = v.rsx.texture(u);
            let on = t.enabled != 0;
            if self.seen.len() < KINDS && self.seen.insert((u, t.offset, t.format, on)) {
                lines.push(format!(
                    "[verify] draw samples unit {u} with nothing bound: {}, {}:0x{:08X} {}x{} fmt \
                     0x{:02X} (frame {})",
                    if on { "enabled" } else { "DISABLED unit" },
                    t.location,
                    t.offset,
                    t.width,
                    t.height,
                    t.format,
                    v.frame
                ));
            }
        }
        lines
    }
}
