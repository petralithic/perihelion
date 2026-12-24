//! A set of non-negative integers that iterates in `CPython`'s `set` order.
//!
//! A few of the ported passes walk a Python `set` while changing state the walk reads, so
//! their output depends on the order `CPython` happens to store the members in. This copies
//! `CPython`'s table (`Objects/setobject.c`): open addressing on `hash(n) == n` with nine
//! linear probes then perturbed jumps, resized to fit `used * 4` (or `* 2` past 50,000)
//! whenever it is three-fifths full, re-inserting in the old table's slot order.

#![warn(clippy::pedantic, clippy::nursery)]

const MIN_SIZE: usize = 8;
const LINEAR_PROBES: usize = 9;
const PERTURB_SHIFT: u32 = 5;

#[derive(Clone, Debug)]
pub struct PySet {
    table: Vec<Option<u64>>,
    used: usize,
}

impl Default for PySet {
    fn default() -> Self {
        Self::new()
    }
}

impl PySet {
    #[must_use]
    pub fn new() -> Self {
        Self {
            table: vec![None; MIN_SIZE],
            used: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.used
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.used == 0
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "Python hashes a u64 to itself here"
    )]
    const fn start(key: u64, mask: usize) -> usize {
        (key as usize) & mask
    }

    /// The slot holding `key`, or the empty slot where it would go.
    fn probe(table: &[Option<u64>], key: u64) -> usize {
        let mask = table.len() - 1;
        let mut i = Self::start(key, mask);
        let mut perturb = key;
        loop {
            let probes = if i + LINEAR_PROBES <= mask {
                LINEAR_PROBES
            } else {
                0
            };
            for (j, slot) in table[i..=i + probes].iter().enumerate() {
                if slot.is_none_or(|k| k == key) {
                    return i + j;
                }
            }
            perturb >>= PERTURB_SHIFT;
            #[allow(clippy::cast_possible_truncation, reason = "size_t arithmetic, masked")]
            {
                i = (i
                    .wrapping_mul(5)
                    .wrapping_add(1)
                    .wrapping_add(perturb as usize))
                    & mask;
            }
        }
    }

    #[must_use]
    pub fn contains(&self, key: u64) -> bool {
        self.table[Self::probe(&self.table, key)].is_some()
    }

    /// `set.add(key)`; true when it was new.
    pub fn insert(&mut self, key: u64) -> bool {
        let slot = Self::probe(&self.table, key);
        if self.table[slot].is_some() {
            return false;
        }
        self.table[slot] = Some(key);
        self.used += 1;
        let mask = self.table.len() - 1;
        if self.used * 5 >= mask * 3 {
            self.resize(if self.used > 50_000 {
                self.used * 2
            } else {
                self.used * 4
            });
        }
        true
    }

    fn resize(&mut self, min_used: usize) {
        let mut size = MIN_SIZE;
        while size <= min_used {
            size <<= 1;
        }
        let old = std::mem::replace(&mut self.table, vec![None; size]);
        for key in old.into_iter().flatten() {
            let slot = Self::probe(&self.table, key);
            self.table[slot] = Some(key);
        }
    }

    /// The members in `CPython`'s iteration order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.table.iter().filter_map(|k| *k)
    }
}

impl Extend<u64> for PySet {
    fn extend<I: IntoIterator<Item = u64>>(&mut self, iter: I) {
        for k in iter {
            self.insert(k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PySet;

    #[test]
    fn iterates_in_cpython_order() {
        // `list({...})` from `CPython` 3.15 for these insertion orders.
        let mut s = PySet::new();
        s.extend([16, 8, 0, 24, 1]);
        assert_eq!(s.iter().collect::<Vec<_>>(), [0, 1, 8, 16, 24]);
        let mut s = PySet::new();
        s.extend([0x1_0000, 0x2_0004, 0x1_0010, 0x3_0008, 0x10, 0x8]);
        assert_eq!(
            s.iter().collect::<Vec<_>>(),
            [0x1_0000, 0x2_0004, 0x3_0008, 0x8, 0x1_0010, 0x10]
        );
    }

    #[test]
    fn matches_cpython_across_resizes() {
        // CPython: 98269 members, sum(i * v for i, v in enumerate(s)) % (1e9 + 7) == 283819404.
        let mut s = PySet::new();
        let mut x: u64 = 1;
        for _ in 0..100_000 {
            x = (x * 1_103_515_245 + 12_345) % (1 << 31);
            s.insert((0x1_0000 + x % 0x80_0000) & !3);
        }
        assert_eq!(s.len(), 98_269);
        let sum = s
            .iter()
            .enumerate()
            .fold(0u64, |a, (i, v)| (a + i as u64 * v) % 1_000_000_007);
        assert_eq!(sum, 283_819_404);
    }
}
