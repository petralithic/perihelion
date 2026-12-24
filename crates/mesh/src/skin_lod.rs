//! Distance levels for skinned replacements: how many levels of smoothing a character gets
//! by how far its root bone is from the camera.
//!
//! A skinned draw's first bone matrix (three float4 rows of the vertex constants, from the
//! register its program indexes from, [`crate::bone_base`]) holds its root's place in its
//! translation column. That point through the view-projection (and the model matrix, when the
//! game has one) gives clip w, the distance along the view. Nearer than [`SkinLod::near`] the
//! draw gets 2 levels, up to [`SkinLod::far`] 1, past it none (the game's own mesh). Each
//! boundary moves by [`SkinLod::margin`] of itself away from the level a root had the frame
//! before, so a character standing at a boundary doesn't flip between levels.
//!
//! Every pass of a frame that sees a root through the same view gets the same level, so a
//! depth pass and the material pass after it always meet. A view with no depth in w (an
//! orthographic shadow map) picks nothing: those draws keep the pack's own replacement.

use std::collections::HashMap;

/// The switch's settings: off unless set ([`crate::hook::set_skin_lod`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinLod {
    /// The game's view-projection: its first vertex-constant register (four rows).
    pub view_projection: u32,
    /// The draw's model matrix: its first register (three rows), when bones aren't in world
    /// space.
    pub model: Option<u32>,
    /// Clip w below which a draw gets 2 levels.
    pub near: f32,
    /// Clip w below which a draw gets 1 level (past it, none).
    pub far: f32,
    /// How far each boundary moves away from a root's last level, as a share of it.
    pub margin: f32,
}

/// The most levels picked.
pub const MAX_LEVELS: u8 = 2;

/// The root bone's translation: the translation column of the three rows from `base`.
#[must_use]
pub fn root(c: &[[f32; 4]], base: u32) -> Option<[f32; 3]> {
    let row = |i: u32| c.get(base.checked_add(i)? as usize).map(|r| r[3]);
    let p = [row(0)?, row(1)?, row(2)?];
    p.iter().all(|x| x.is_finite()).then_some(p)
}

/// Clip w of `p` through the view in `c` (`cfg`'s registers). `None` when a register is
/// missing or the view has no depth in w (orthographic).
#[must_use]
pub fn depth(c: &[[f32; 4]], p: [f32; 3], cfg: &SkinLod) -> Option<f32> {
    let m = crate::virt::object_to_clip(c, cfg.view_projection, cfg.model)?;
    let w = m[3];
    if w[0].abs() + w[1].abs() + w[2].abs() < 1e-6 {
        return None;
    }
    let d = w[0].mul_add(p[0], w[1].mul_add(p[1], w[2].mul_add(p[2], w[3])));
    d.is_finite().then_some(d)
}

/// The levels for a root at clip w `depth`, given its level last frame (`None`: not seen).
#[must_use]
pub fn pick(depth: f32, prior: Option<u8>, cfg: &SkinLod) -> u8 {
    // A boundary the root was nearer than last frame moves out, one it was past moves in.
    let edge = |b: f32, level: u8| match prior {
        None => b,
        Some(p) if p >= level => b * (1.0 + cfg.margin),
        Some(_) => b * (1.0 - cfg.margin),
    };
    if depth < edge(cfg.near, 2) {
        2
    } else {
        u8::from(depth < edge(cfg.far, 1))
    }
}

/// Each root's level, kept from frame to frame on the drawing thread.
#[derive(Default)]
pub struct Track {
    frame: u32,
    /// This frame's picks by root and view (bits), so every pass through a view agrees.
    now: HashMap<([u32; 3], u32), u8>,
    /// Last frame's roots and levels, for the margin.
    last: Vec<([f32; 3], u8)>,
    cur: Vec<([f32; 3], u8)>,
}

impl Track {
    /// The levels for root `p` at clip w `depth` in frame `frame`; `view` tells views apart
    /// (any hash of the view's w row).
    pub fn level(&mut self, frame: u32, p: [f32; 3], view: u32, depth: f32, cfg: &SkinLod) -> u8 {
        if frame != self.frame {
            self.frame = frame;
            self.now.clear();
            std::mem::swap(&mut self.last, &mut self.cur);
            self.cur.clear();
        }
        let key = (p.map(f32::to_bits), view);
        if let Some(&l) = self.now.get(&key) {
            return l;
        }
        // Last frame's nearest root within the margin's reach: the same character, moved.
        let reach = cfg.margin * depth.abs();
        let prior = self
            .last
            .iter()
            .map(|&(q, l)| {
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                (d[0].mul_add(d[0], d[1].mul_add(d[1], d[2] * d[2])), l)
            })
            .filter(|&(d2, _)| d2 <= reach * reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|x| x.1);
        let l = pick(depth, prior, cfg);
        self.now.insert(key, l);
        // A root a second view sees too (depth then material) is kept once.
        let bits = p.map(f32::to_bits);
        if !self.cur.iter().any(|&(q, _)| q.map(f32::to_bits) == bits) {
            self.cur.push((p, l));
        }
        l
    }
}

/// The levels a replacement with `tris` triangles has over an original with `orig`: Loop
/// subdivision makes 4 of each triangle per level. `None` when the count is no whole number of
/// levels (within a quarter): an adaptive smoothing ([`crate::subdiv::Options::adaptive`]).
#[must_use]
pub const fn levels_of(tris: u64, orig: u64) -> Option<u8> {
    if orig == 0 {
        return None;
    }
    let mut level = 0;
    let mut full = orig;
    while level <= MAX_LEVELS {
        // Within a quarter of `full` either way.
        if 4 * tris >= 3 * full && 4 * tris <= 5 * full {
            return Some(level);
        }
        full *= 4;
        level += 1;
    }
    None
}

/// The key a replacement smoothed at `levels` is kept under, apart from `key`'s own.
#[must_use]
pub const fn key_at(key: u64, levels: u8) -> u64 {
    (key ^ 0x5bd1_e995_9e37_79b9u64.wrapping_mul(levels as u64 + 1)).rotate_left(17)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: SkinLod = SkinLod {
        view_projection: 0,
        model: None,
        near: 10.0,
        far: 30.0,
        margin: 0.1,
    };

    #[test]
    fn levels_by_distance_without_history() {
        assert_eq!(pick(5.0, None, &CFG), 2);
        assert_eq!(pick(10.5, None, &CFG), 1);
        assert_eq!(pick(29.0, None, &CFG), 1);
        assert_eq!(pick(31.0, None, &CFG), 0);
    }

    #[test]
    fn a_root_near_a_boundary_keeps_its_level() {
        // Just past `near` (within the margin): 2 stays 2, 1 stays 1.
        assert_eq!(pick(10.5, Some(2), &CFG), 2);
        assert_eq!(pick(10.5, Some(1), &CFG), 1);
        // Just inside `near`: 1 stays 1 until it is a margin nearer.
        assert_eq!(pick(9.5, Some(1), &CFG), 1);
        assert_eq!(pick(8.9, Some(1), &CFG), 2);
        // Past the margin it changes.
        assert_eq!(pick(11.1, Some(2), &CFG), 1);
        // The far boundary likewise.
        assert_eq!(pick(32.0, Some(1), &CFG), 1);
        assert_eq!(pick(33.1, Some(1), &CFG), 0);
        assert_eq!(pick(28.0, Some(0), &CFG), 0);
        assert_eq!(pick(26.9, Some(0), &CFG), 1);
    }

    #[test]
    fn the_root_is_the_first_bone_matrix_translation_through_the_view() {
        // A view-projection whose w is z (looking down +z), then bone rows at register 4.
        let mut c = vec![[0.0f32; 4]; 8];
        c[0] = [1.0, 0.0, 0.0, 0.0];
        c[1] = [0.0, 1.0, 0.0, 0.0];
        c[2] = [0.0, 0.0, 1.0, -0.1];
        c[3] = [0.0, 0.0, 1.0, 0.0];
        c[4] = [1.0, 0.0, 0.0, 2.0];
        c[5] = [0.0, 1.0, 0.0, 3.0];
        c[6] = [0.0, 0.0, 1.0, 25.0];
        let p = root(&c, 4).expect("root");
        assert_eq!(p, [2.0, 3.0, 25.0]);
        assert_eq!(depth(&c, p, &CFG), Some(25.0));
        assert_eq!(root(&c, 6), None, "rows past the block");
        // Orthographic: w is 1 everywhere, so no pick.
        c[3] = [0.0, 0.0, 0.0, 1.0];
        assert_eq!(depth(&c, p, &CFG), None);
    }

    #[test]
    fn every_pass_of_a_frame_agrees_and_history_follows_a_moving_root() {
        let mut t = Track::default();
        let p = [0.0, 0.0, 10.5];
        // Frame 1, no history: 1 level, the same for a second pass through the view.
        assert_eq!(t.level(1, p, 7, 10.5, &CFG), 1);
        assert_eq!(t.level(1, p, 7, 10.5, &CFG), 1);
        // Frame 2, moved a little nearer (inside `near` but not by the margin): still 1.
        let q = [0.0, 0.0, 9.6];
        assert_eq!(t.level(2, q, 7, 9.6, &CFG), 1);
        // Frame 3, nearer than the margin: 2; frames 4 and 5, back out just past `near`:
        // kept at 2.
        let r = [0.0, 0.0, 8.8];
        assert_eq!(t.level(3, r, 7, 8.8, &CFG), 2);
        assert_eq!(t.level(4, [0.0, 0.0, 9.7], 7, 9.7, &CFG), 2);
        assert_eq!(t.level(5, [0.0, 0.0, 10.5], 7, 10.5, &CFG), 2);
        // Another character far from it has no history: picked plainly.
        assert_eq!(t.level(5, [50.0, 0.0, 10.4], 7, 10.4, &CFG), 1);
    }

    #[test]
    fn levels_from_triangle_counts() {
        assert_eq!(levels_of(100, 100), Some(0));
        assert_eq!(levels_of(410, 100), Some(1));
        assert_eq!(levels_of(1600, 100), Some(2));
        assert_eq!(levels_of(5, 0), None);
        assert_eq!(levels_of(180, 100), None, "adaptive");
        assert_ne!(key_at(42, 1), key_at(42, 2));
        assert_ne!(key_at(42, 1), 42);
    }
}
