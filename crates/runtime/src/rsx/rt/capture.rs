//! A frame's captured draws, whatever builds and traces them (Metal, or plain Vulkan).
//!
//! Each scene draw the backend captures stores its vertices into the capture buffer from its
//! capture vertex program ([`super::hlsl`]); [`Frame::capture`] appends its triangles, rebased
//! for the structure build, to the frame's index list and records the draw. The backend that
//! owns the index list's storage hands its room and memory in, so the bookkeeping (draw keys,
//! which depth target is the scene's, kept meshes that skip their capture, growth) is one
//! piece of code for every backend.

use std::collections::{HashMap, HashSet};

/// A captured draw: key, first index in the list, triangles, first vertex, vertices, material
/// ([`super::material`]).
pub type CapDraw = (u64, u32, u32, u32, u32, u32);
/// A draw by (key, occurrence): first index, triangles, first vertex, vertices, material.
pub type Occurrence = ((u64, u32), (u32, u32, u32, u32, u32));

/// Starting sizes; a frame that runs out grows the next frame's to twice what it wanted.
pub const START_VERTICES: u32 = 1 << 20;
pub const START_INDICES: u32 = 3 << 20;
/// Draws a frame with a model-matrix slot in world mode (more stay out of the structure).
pub const MAX_SLOTS: u32 = 4096;
/// Vertices kept free at the capture buffer's end for world mode's transform (three float4
/// rows, 16-byte aligned) and the draws' model matrices after it.
pub const XFORM_VERTS: u32 = ((48 + MAX_SLOTS as usize * 48 + 16) / 12 + 1) as u32;
/// Index lists in flight: the backend keeps three frames on the GPU, plus the one recording.
pub const SLOTS: usize = 4;
/// An arena mesh's draws skip their capture except one frame in this many (staggered by
/// key), which measures it again.
pub const RECAPTURE_EVERY: u64 = 8;

/// What one capture returns to the backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Captured {
    /// The draw's first vertex in the capture buffer.
    pub base: u32,
    /// The end of the draw's indices in the frame's list.
    pub idx_end: u32,
    /// Its model-matrix slot (its place in the frame's draws).
    pub slot: u32,
    /// Not captured: a kept mesh whose hits read its arena copy, drawn with the game's own
    /// vertex program (the others are 0).
    pub uncaptured: bool,
}

/// A draw's identity across frames: its counts and a sample of its indices (with the
/// occurrence count, for the same mesh drawn more than once). Not the depth target: the
/// backend's handle for it changes when targets are made again (a new area, a resolution
/// change), which would make every mesh new.
#[must_use]
pub fn draw_key(vertex_count: u32, tris: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |v: u32| {
        h = (h ^ u64::from(v))
            .wrapping_mul(0x0100_0000_01b3)
            .rotate_left(5);
    };
    mix(vertex_count);
    mix(tris.len() as u32);
    let step = (tris.len() / 32).max(1);
    for i in tris.iter().step_by(step) {
        mix(*i);
    }
    h
}

/// The primitive-restart index of a 32-bit index list (Vulkan's for `UINT32`).
pub const RESTART: u32 = u32::MAX;

/// The triangle indices of a draw: its own list, or a strip or plain list spelled out. A strip's
/// odd triangles swap their first two corners, so every triangle keeps the strip's winding, and
/// a restart index ends the strip (no triangle spans it; the next one starts even again).
#[must_use]
pub fn triangle_indices(vertex_count: u32, indices: Option<&[u32]>, strip: bool) -> Vec<u32> {
    let seq: Vec<u32>;
    let src = if let Some(i) = indices {
        i
    } else {
        seq = (0..vertex_count).collect();
        &seq
    };
    if strip {
        src.split(|&i| i == RESTART)
            .flat_map(|run| {
                run.windows(3).enumerate().map(|(k, w)| {
                    if k % 2 == 0 {
                        [w[0], w[1], w[2]]
                    } else {
                        [w[1], w[0], w[2]]
                    }
                })
            })
            .flatten()
            .collect()
    } else {
        src[..src.len() - src.len() % 3].to_vec()
    }
}

/// How many triangles [`triangle_indices`] makes of a draw at most (a strip's restarts make
/// fewer), without making them: picks the scene's depth target and skips the rest.
#[must_use]
pub fn triangle_count(vertex_count: u32, indices: Option<&[u32]>, strip: bool) -> u64 {
    let n = indices.map_or(u64::from(vertex_count), |i| i.len() as u64);
    if strip { n.saturating_sub(2) } else { n / 3 }
}

/// The frame's draws within its first `encoded` indices, keyed by (draw key, occurrence),
/// with their first index and their first triangle and count.
pub fn occurrences(draws: &[CapDraw], encoded: u32) -> impl Iterator<Item = Occurrence> + '_ {
    let mut seen = HashMap::<u64, u32>::new();
    draws
        .iter()
        .take_while(move |d| d.1 + d.2 * 3 <= encoded)
        .map(move |&(k, start, t, base, vc, m)| {
            let n = seen.entry(k).or_insert(0);
            *n += 1;
            ((k, *n - 1), (start, t, base, vc, m))
        })
}

/// One draw to capture, as the backend describes it.
#[derive(Clone, Copy, Debug)]
pub struct Draw<'a> {
    pub vertex_count: u32,
    pub indices: Option<&'a [u32]>,
    pub strip: bool,
    /// The depth target it draws into (the scene's is the one with the most triangles).
    pub depth: u32,
    pub material: u32,
    /// The backend can draw it with the game's own vertex program (a kept mesh may skip).
    pub may_skip: bool,
}

/// The backend's side of one capture.
pub struct Room<'a> {
    /// Vertices and indices the capture buffer and this frame's index list hold.
    pub verts: u32,
    pub idxs: u32,
    /// World mode: indices count from the draw's first vertex, and draws have model slots.
    pub world: bool,
    /// World mode: whether a key's mesh is kept in an arena (its capture may be skipped).
    pub arena: &'a dyn Fn(u64) -> bool,
}

/// A frame's capture bookkeeping.
#[derive(Debug)]
pub struct Frame {
    /// Vertices and indices captured so far.
    pub verts: u32,
    pub idxs: u32,
    /// Indices the GPU has been handed (draws encoded) by the last trace.
    pub encoded: u32,
    /// The frame's structure is built: later draws are not captured.
    pub built: bool,
    /// What the next frame's buffers should hold.
    pub want_verts: u32,
    pub want_idxs: u32,
    /// The depth target the scene pass draws into: last frame's with the most triangles
    /// (0 takes every candidate).
    pub scene_depth: u32,
    pub depth_tris: Vec<(u32, u64)>,
    /// This frame's captured draws.
    pub draws: Vec<CapDraw>,
    /// World mode: this frame's draws of arena meshes that skipped their capture (key,
    /// material), the keys drawn so far, and the frame count (each such mesh is still
    /// captured one frame in [`RECAPTURE_EVERY`], so one that starts to move is dropped).
    pub uncaptured: Vec<(u64, u32)>,
    pub frame_keys: HashSet<u64>,
    pub frame_no: u64,
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            verts: 0,
            idxs: 0,
            encoded: 0,
            built: false,
            want_verts: START_VERTICES,
            want_idxs: START_INDICES,
            scene_depth: 0,
            depth_tris: Vec::new(),
            draws: Vec::new(),
            uncaptured: Vec::new(),
            frame_keys: HashSet::new(),
            frame_no: 0,
        }
    }
}

impl Frame {
    /// Captures `d`: `None` when it isn't (not the scene's depth target, the structure is
    /// built, or no room: the next frame's `want_*` grow). `write(start, len)` gives the
    /// index list's memory for the draw's indices.
    pub fn capture<'w>(
        &mut self,
        d: &Draw<'_>,
        room: &Room<'_>,
        write: impl FnOnce(usize, usize) -> Option<&'w mut [u32]>,
    ) -> Option<Captured> {
        // Every capturing draw comes here, shadow and other off-scene passes too: count its
        // triangles without spelling them out, and spell them out only for a draw kept.
        let n = triangle_count(d.vertex_count, d.indices, d.strip);
        match self.depth_tris.iter_mut().find(|(dt, _)| *dt == d.depth) {
            Some((_, c)) => *c += n,
            None => self.depth_tris.push((d.depth, n)),
        }
        if self.built || n == 0 || (self.scene_depth != 0 && d.depth != self.scene_depth) {
            return None;
        }
        let tris = triangle_indices(d.vertex_count, d.indices, d.strip);
        if tris.is_empty() {
            return None;
        }
        let key = draw_key(d.vertex_count, &tris);
        let first = self.frame_keys.insert(key);
        if d.may_skip
            && first
            && !self.draws.is_empty()
            && !self
                .frame_no
                .wrapping_add(key)
                .is_multiple_of(RECAPTURE_EVERY)
            && room.world
            && (room.arena)(key)
        {
            self.uncaptured.push((key, d.material));
            return Some(Captured {
                uncaptured: true,
                ..Captured::default()
            });
        }
        if room.world && self.draws.len() >= MAX_SLOTS as usize {
            return None;
        }
        let slot = self.draws.len() as u32;
        let verts = self.verts.checked_add(d.vertex_count)?;
        let idxs = self.idxs.checked_add(u32::try_from(tris.len()).ok()?)?;
        if verts > room.verts || idxs > room.idxs {
            self.want_verts = self.want_verts.max(verts.saturating_mul(2));
            self.want_idxs = self.want_idxs.max(idxs.saturating_mul(2));
            return None;
        }
        let dst = write(self.idxs as usize, tris.len())?;
        let base = self.verts;
        // World mode indexes from the draw's first vertex (its bottom level may be kept in an
        // arena); ray space from the buffer's start.
        let rebase = if room.world { 0 } else { base };
        for (o, &i) in dst.iter_mut().zip(&tris) {
            // An index past the draw's vertices (never expected) folds onto its first one.
            *o = rebase + if i < d.vertex_count { i } else { 0 };
        }
        self.draws.push((
            key,
            self.idxs,
            u32::try_from(tris.len() / 3).ok()?,
            base,
            d.vertex_count,
            d.material,
        ));
        self.verts = verts;
        self.idxs = idxs;
        Some(Captured {
            base,
            idx_end: idxs,
            slot,
            uncaptured: false,
        })
    }

    /// A captured draw has been encoded: its triangles are on the GPU's way to the build.
    pub fn note_encoded(&mut self, idx_end: u32) {
        self.encoded = self.encoded.max(idx_end);
    }

    /// The frame has been handed to the GPU: the next one starts empty, and its scene depth
    /// target is this one's with the most triangles.
    pub fn end(&mut self) {
        self.scene_depth = self
            .depth_tris
            .iter()
            .max_by_key(|(_, n)| *n)
            .map_or(0, |(d, _)| *d);
        self.depth_tris.clear();
        self.draws.clear();
        self.uncaptured.clear();
        self.frame_keys.clear();
        self.frame_no += 1;
        self.verts = 0;
        self.idxs = 0;
        self.encoded = 0;
        self.built = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_count_matches_the_spelled_out_lists() {
        for (vc, idx, strip) in [
            (4, None, true),
            (5, None, false),
            (0, Some(&[3u32, 1, 2, 7][..]), false),
            (0, Some(&[0u32, 1, 2, 3, 4][..]), true),
            (1, None, true),
            (0, Some(&[][..]), false),
        ] {
            assert_eq!(
                triangle_count(vc, idx, strip),
                triangle_indices(vc, idx, strip).len() as u64 / 3
            );
        }
    }

    #[test]
    fn strips_and_plain_lists_become_triangle_lists() {
        assert_eq!(triangle_indices(4, None, true), vec![0, 1, 2, 2, 1, 3]);
        // A restart ends the strip: nothing spans it, and the next run starts even.
        assert_eq!(
            triangle_indices(0, Some(&[0, 1, 2, 3, RESTART, 4, 5, 6, 7]), true),
            vec![0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]
        );
        assert!(triangle_indices(0, Some(&[0, 1, RESTART, 2, 3]), true).is_empty());
        assert_eq!(triangle_indices(5, None, false), vec![0, 1, 2]);
        assert_eq!(
            triangle_indices(0, Some(&[3, 1, 2, 7]), false),
            vec![3, 1, 2]
        );
    }

    fn draw(n: u32, depth: u32) -> Draw<'static> {
        Draw {
            vertex_count: n,
            indices: None,
            strip: false,
            depth,
            material: 7,
            may_skip: false,
        }
    }

    #[test]
    fn draws_rebase_onto_one_list_and_grow_when_out_of_room() {
        let mut f = Frame::default();
        let mut list = vec![0u32; 12];
        let none = |_: u64| false;
        let room = Room {
            verts: 100,
            idxs: 12,
            world: false,
            arena: &none,
        };
        let a = f.capture(&draw(3, 1), &room, |s, n| Some(&mut list[s..s + n]));
        assert_eq!(
            a,
            Some(Captured {
                base: 0,
                idx_end: 3,
                slot: 0,
                uncaptured: false
            })
        );
        let mut list2 = list.clone();
        let b = f.capture(&draw(6, 1), &room, |s, n| Some(&mut list2[s..s + n]));
        assert_eq!(b.map(|c| (c.base, c.idx_end, c.slot)), Some((3, 9, 1)));
        assert_eq!(&list2[3..9], &[3, 4, 5, 6, 7, 8]);
        // Out of room: not captured, and the next frame wants twice what it needed.
        assert_eq!(f.capture(&draw(6, 1), &room, |_, _| None), None);
        assert_eq!(f.want_idxs, START_INDICES.max(30));
        f.end();
        // The scene's depth target is the one with the most triangles last frame.
        assert_eq!(f.scene_depth, 1);
        assert_eq!(f.capture(&draw(3, 2), &room, |_, _| None), None);
        assert_eq!((f.verts, f.idxs, f.draws.len()), (0, 0, 0));
    }
}
