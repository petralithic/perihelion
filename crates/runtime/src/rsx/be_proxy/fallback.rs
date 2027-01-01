//! Geometry the real backend refused: the worker's CPU copies, so draws already queued
//! behind a failed `geom_upload` (GPU geometry heap full or evicted) still draw through the
//! backend's plain `draw` instead of vanishing until the engine sees `geom_failed` and
//! re-uploads. Only refused uploads are kept; a successful upload keeps nothing.
//!
//! Worker-owned (no locks). A refused upload's vertex payload is taken from its record when
//! it is a heap block (no copy at the failure point) and copied from the ring otherwise.
//! Kept bytes are bounded by [`MAX_BYTES`], oldest dropped first; an entry lives until its
//! handle's release or a geometry reset. Fallback draws rebase indices in one grow-only
//! scratch buffer, so a draw allocates nothing once it has grown.

use super::handles::Fx;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;

/// The most bytes kept for refused uploads.
pub const MAX_BYTES: u64 = 64 << 20;

struct Payload {
    vtx: Box<[u8]>,
    idx: Box<[u32]>,
    /// Which `put` made it: an `order` entry for an older one is stale.
    seq: u64,
}

impl Payload {
    fn bytes(&self) -> u64 {
        self.vtx.len() as u64 + self.idx.len() as u64 * 4
    }
}

/// The indices a fallback draw takes.
pub enum Indices<'a> {
    /// The block's own (`draw_cached`).
    Own,
    /// 32-bit indices from the record, rebased by `vofs` (`draw_cached_vi`).
    U32(&'a [u32]),
    /// The guest's big-endian 16-bit indices, rebased by `vofs` (`draw_cached_vi16`).
    Be16(&'a [u8]),
    /// The same in the host's order, from the backend (`draw_cached_kept16`).
    U16(&'a [u16]),
}

/// A draw the fallback makes: vertices, vertex count, stride and indices (empty for none).
pub struct Plain<'a> {
    pub vtx: &'a [u8],
    pub idx: &'a [u32],
}

#[derive(Default)]
pub struct Fallback {
    map: HashMap<u32, Payload, BuildHasherDefault<Fx>>,
    /// Insertion order (handle, `put` number), for dropping the oldest; an entry whose
    /// payload is gone or was put again since is skipped.
    order: VecDeque<(u32, u64)>,
    seq: u64,
    bytes: u64,
    scratch: Vec<u32>,
}

impl Fallback {
    /// Keep `vtx` and `idx` for refused handle `v`. `vtx` comes already owned (taken from the
    /// record's heap block) or is copied here.
    pub fn put(&mut self, v: u32, vtx: Box<[u8]>, idx: &[u8]) {
        self.drop_v(v);
        let idx: Box<[u32]> = idx
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_ne_bytes(c))
            .collect();
        let p = Payload { vtx, idx, seq: 0 };
        let need = p.bytes();
        if p.vtx.is_empty() || need > MAX_BYTES {
            return;
        }
        while self.bytes + need > MAX_BYTES {
            let Some((old, seq)) = self.order.pop_front() else {
                break;
            };
            if self.map.get(&old).is_some_and(|o| o.seq == seq)
                && let Some(o) = self.map.remove(&old)
            {
                self.bytes -= o.bytes();
            }
        }
        self.seq += 1;
        self.bytes += need;
        self.map.insert(v, Payload { seq: self.seq, ..p });
        self.order.push_back((v, self.seq));
        self.compact();
    }

    /// Drops stale `order` entries once they outnumber the live ones, so refused uploads that
    /// are released (or put again) never grow it without bound.
    fn compact(&mut self) {
        if self.order.len() > 2 * self.map.len() + 16 {
            let map = &self.map;
            self.order
                .retain(|(v, seq)| map.get(v).is_some_and(|p| p.seq == *seq));
        }
    }

    /// `v` was released.
    pub fn drop_v(&mut self, v: u32) {
        if let Some(o) = self.map.remove(&v) {
            self.bytes -= o.bytes();
        }
        if self.map.is_empty() {
            self.order.clear();
        } else {
            self.compact();
        }
    }

    /// Every block went (a geometry reset or shutdown).
    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.bytes = 0;
    }

    /// The plain draw that stands in for a cached draw of `geom`, if it was refused and the
    /// draw fits what was kept.
    pub fn plain<'a>(
        &'a mut self,
        geom: u32,
        vcount: u32,
        stride: u32,
        icount: u32,
        vofs: i32,
        ix: Indices<'a>,
    ) -> Option<Plain<'a>> {
        let p = self.map.get(&geom)?;
        if vcount == 0 || stride == 0 || u64::from(vcount) * u64::from(stride) > p.vtx.len() as u64
        {
            return None;
        }
        let n = icount as usize;
        let rebase = |i: u32| i.wrapping_add_signed(vofs);
        let to = &mut self.scratch;
        to.clear();
        let idx: &[u32] = match ix {
            Indices::Own => p.idx.get(..n)?,
            Indices::U32(i) if vofs == 0 => i.get(..n)?,
            Indices::U32(i) => {
                to.extend(i.get(..n)?.iter().map(|&i| rebase(i)));
                to
            }
            Indices::U16(i) => {
                to.extend(i.get(..n)?.iter().map(|&i| rebase(i.into())));
                to
            }
            Indices::Be16(b) => {
                let be = b.get(..n * 2)?.as_chunks().0.iter();
                to.extend(be.map(|&i| rebase(u16::from_be_bytes(i).into())));
                to
            }
        };
        Some(Plain { vtx: &p.vtx, idx })
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idx(i: &[u32]) -> Vec<u8> {
        i.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    #[test]
    fn keeps_refused_and_rebases() {
        let mut f = Fallback::default();
        f.put(3, vec![0u8; 48].into(), &idx(&[0, 1, 2]));
        let p = f.plain(3, 4, 12, 3, 0, Indices::Own).unwrap();
        assert_eq!((p.vtx.len(), p.idx), (48, &[0, 1, 2][..]));
        let p = f.plain(3, 4, 12, 2, 1, Indices::U32(&[0, 2])).unwrap();
        assert_eq!(p.idx, &[1, 3]);
        let p = f
            .plain(3, 4, 12, 2, 1, Indices::Be16(&[0, 0, 0, 2]))
            .unwrap();
        assert_eq!(p.idx, &[1, 3]);
        let p = f.plain(3, 4, 12, 2, 1, Indices::U16(&[0, 2])).unwrap();
        assert_eq!(p.idx, &[1, 3]);
        assert!(
            f.plain(3, 5, 12, 3, 0, Indices::Own).is_none(),
            "more vertices than kept"
        );
        assert!(f.plain(4, 4, 12, 3, 0, Indices::Own).is_none());
        f.drop_v(3);
        assert!(f.plain(3, 4, 12, 3, 0, Indices::Own).is_none());
    }

    #[test]
    fn bounded_oldest_first() {
        let mut f = Fallback::default();
        let half = (MAX_BYTES / 2) as usize;
        f.put(1, vec![0u8; half].into(), &[]);
        f.put(2, vec![0u8; half].into(), &[]);
        f.put(3, vec![0u8; 16].into(), &[]);
        assert_eq!(f.len(), 2);
        assert!(f.map.contains_key(&2) && f.map.contains_key(&3));
        f.clear();
        assert_eq!((f.len(), f.bytes), (0, 0));
    }

    #[test]
    fn put_again_keeps_the_newest_and_order_stays_bounded() {
        let mut f = Fallback::default();
        let third = (MAX_BYTES * 2 / 5) as usize;
        f.put(1, vec![0u8; third].into(), &[]);
        f.put(2, vec![0u8; third].into(), &[]);
        f.put(1, vec![0u8; third].into(), &[]);
        // Full: the oldest live payload (2) goes, not the newest put of 1.
        f.put(3, vec![0u8; third].into(), &[]);
        assert!(f.map.contains_key(&1) && f.map.contains_key(&3));
        assert!(!f.map.contains_key(&2));
        f.put(9, vec![0u8; 16].into(), &[]);
        for v in 100..10_000 {
            f.put(v, vec![0u8; 16].into(), &[]);
            f.drop_v(v);
        }
        assert!(f.order.len() <= 2 * f.map.len() + 17, "{}", f.order.len());
    }
}
