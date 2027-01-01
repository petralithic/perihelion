//! A table by 64-bit keys, four ways a set: what both caches look draws up in.

use std::ops::{Index, IndexMut};

const WAYS: usize = 4;

/// The keys of a set, 0 where it is empty: a lookup reads one cache line and no entry.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Tags([u64; WAYS]);

/// What a table holds.
///
/// # Safety
///
/// All zero bytes are a valid value.
pub unsafe trait Entry {}

/// `SETS` is a power of two.
pub struct Table<T, const SETS: usize> {
    tags: Box<[Tags]>,
    /// `WAYS` a set.
    entries: Box<[T]>,
}

impl<T: Entry, const SETS: usize> Default for Table<T, SETS> {
    fn default() -> Self {
        // SAFETY (both): tags are integers, and `Entry` says it of `T`. The pages come zeroed
        // from the system, so what no draw touches costs nothing.
        let (tags, entries) = unsafe {
            (
                Box::new_zeroed_slice(SETS).assume_init(),
                Box::new_zeroed_slice(SETS * WAYS).assume_init(),
            )
        };
        Self { tags, entries }
    }
}

impl<T: Entry, const SETS: usize> Table<T, SETS> {
    const fn set_of(key: u64) -> usize {
        const { assert!(SETS.is_power_of_two()) }
        (key >> 32) as usize % SETS
    }

    /// Where `key`, never 0, is.
    #[inline]
    #[must_use]
    pub fn find(&self, key: u64) -> Option<usize> {
        let set = Self::set_of(key);
        let way = self.tags[set].0.iter().position(|&t| t == key)?;
        Some(set * WAYS + way)
    }

    /// The place a new key takes: an empty one, else that of the entry ranked lowest.
    pub fn place<R: Ord + Default>(&self, key: u64, rank: impl Fn(&T) -> R) -> usize {
        let set = Self::set_of(key);
        let ways = set * WAYS..(set + 1) * WAYS;
        let by = |&(at, &tag): &(usize, &u64)| match tag {
            0 => (false, R::default()),
            _ => (true, rank(&self.entries[at])),
        };
        ways.zip(&self.tags[set].0)
            .min_by_key(by)
            .map_or(set * WAYS, |(at, _)| at)
    }

    /// Fills an empty place that [`Self::place`] gave for `key`.
    pub fn put(&mut self, at: usize, key: u64, entry: T) {
        self.tags[at / WAYS].0[at % WAYS] = key;
        self.entries[at] = entry;
    }

    /// Empties a place.
    pub fn take(&mut self, at: usize) -> Option<T>
    where
        T: Default,
    {
        let tag = std::mem::take(&mut self.tags[at / WAYS].0[at % WAYS]);
        (tag != 0).then(|| std::mem::take(&mut self.entries[at]))
    }

    /// The entries and where they are.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> {
        let tags = self.tags.iter().flat_map(|t| t.0).enumerate();
        tags.filter(|&(_, tag)| tag != 0)
            .map(|(at, _)| (at, &self.entries[at]))
    }
}

impl<T, const SETS: usize> Index<usize> for Table<T, SETS> {
    type Output = T;

    #[inline]
    fn index(&self, at: usize) -> &T {
        &self.entries[at]
    }
}

impl<T, const SETS: usize> IndexMut<usize> for Table<T, SETS> {
    #[inline]
    fn index_mut(&mut self, at: usize) -> &mut T {
        &mut self.entries[at]
    }
}
