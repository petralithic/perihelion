//! Repeated vertex references collapsed in first-use order (`rsx_vertex_remap_*`), so each
//! distinct vertex is fetched once and an index buffer rebuilds the occurrences.
//!
//! An ordinary indexed mesh (one base index, ids in a compact range) uses a table indexed by
//! the id; anything else a linear-probe hash. Both tag entries with a generation, so a draw
//! starts without clearing the tables.

use super::Ref;

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    value: u32,
    generation: u32,
}

/// The tables behind one `rsx_vertex_remap`, kept from draw to draw.
#[derive(Default)]
pub struct Remap {
    /// Each occurrence's unique index (grows to the largest draw).
    occurrence: Vec<u32>,
    slots: Vec<Slot>,
    /// `(generation << 32) | unique`, by vertex id minus the draw's lowest.
    direct: Vec<u64>,
    generation: u32,
    /// References in the last build.
    len: usize,
}

/// A key's home slot in a table of `64 - shift` bits: Fibonacci hashing, one multiply,
/// taking the product's top bits (which depend on every key bit). The C ran the two-multiply
/// `murmur3` finaliser; the order references are numbered in does not depend on the hash.
const fn home(key: u64, shift: u32) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

impl Remap {
    /// Rewrite `refs` to its distinct references in first-use order and map each occurrence
    /// to its index there ([`Self::occurrences`]); the number of distinct references, or
    /// None when there are too many to hash.
    pub fn build(&mut self, refs: &mut [Ref]) -> Option<u32> {
        let count = u32::try_from(refs.len())
            .ok()
            .filter(|&c| c <= u32::MAX / 2)?;
        self.len = refs.len();
        if count == 0 {
            return Some(0);
        }
        if self.occurrence.len() < refs.len() {
            self.occurrence.resize(refs.len(), 0);
        }
        let want = (count * 2).next_power_of_two().max(16) as usize;
        if want > self.slots.len() {
            self.slots = vec![Slot::default(); want];
            self.generation = 1;
            self.direct.fill(0);
        } else {
            self.generation = self.generation.wrapping_add(1);
            if self.generation == 0 {
                self.slots.fill(Slot::default());
                self.direct.fill(0);
                self.generation = 1;
            }
        }
        Some(self.direct(refs).unwrap_or_else(|| self.hashed(refs)))
    }

    /// The id-indexed table, when every reference has the same base and the ids span at most
    /// four per reference (plus 4096).
    fn direct(&mut self, refs: &mut [Ref]) -> Option<u32> {
        let b0 = refs[0].base_index;
        let (mut lo, mut hi, mut same) = (u32::MAX, 0, true);
        for r in &*refs {
            lo = lo.min(r.vertex_id);
            hi = hi.max(r.vertex_id);
            same &= r.base_index == b0;
        }
        let range = u64::from(hi - lo) + 1;
        if !same || range > refs.len() as u64 * 4 + 4096 {
            return None;
        }
        // At most four per reference plus 4096: fits.
        let range = range as usize;
        if range > self.direct.len() {
            self.direct.resize(range, 0);
        }
        let generation = u64::from(self.generation) << 32;
        let direct = &mut self.direct[..range];
        let occurrence = &mut self.occurrence[..refs.len()];
        let mut unique = 0u32;
        for i in 0..refs.len() {
            let r = refs[i];
            let d = &mut direct[(r.vertex_id - lo) as usize];
            occurrence[i] = if *d & !0xFFFF_FFFF == generation {
                *d as u32
            } else {
                *d = generation | u64::from(unique);
                // unique <= i < refs.len()
                refs[unique as usize] = r;
                unique += 1;
                unique - 1
            };
        }
        Some(unique)
    }

    fn hashed(&mut self, refs: &mut [Ref]) -> u32 {
        let generation = self.generation;
        let slots = &mut self.slots[..];
        let mask = slots.len() - 1;
        let shift = 64 - slots.len().trailing_zeros();
        let occurrence = &mut self.occurrence[..refs.len()];
        let mut unique = 0u32;
        for i in 0..refs.len() {
            let r = refs[i];
            let key = (u64::from(r.base_index) << 32) | u64::from(r.vertex_id);
            let mut at = home(key, shift);
            occurrence[i] = loop {
                let s = &mut slots[at];
                if s.generation != generation {
                    *s = Slot {
                        key,
                        value: unique,
                        generation,
                    };
                    refs[unique as usize] = r;
                    unique += 1;
                    break unique - 1;
                }
                if s.key == key {
                    break s.value;
                }
                at = (at + 1) & mask;
            };
        }
        unique
    }

    /// Each occurrence of the last build's index among its distinct references.
    #[must_use]
    pub fn occurrences(&self) -> &[u32] {
        &self.occurrence[..self.len]
    }

    /// `rsx_vertex_remap_index`: occurrence `i`'s distinct index, or `i` past the last build
    /// (the C returned an earlier, longer draw's entry there).
    #[must_use]
    pub fn index(&self, i: u32) -> u32 {
        self.occurrences().get(i as usize).copied().unwrap_or(i)
    }
}
